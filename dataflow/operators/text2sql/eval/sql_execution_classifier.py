import pandas as pd
import os
import re
from concurrent.futures import ThreadPoolExecutor, as_completed
from tqdm import tqdm
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.core import LLMServingABC
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.text2sql.database_manager import DatabaseManager


@OPERATOR_REGISTRY.register()
class SQLExecutionClassifier(OperatorABC):
    def __init__(self,
                llm_serving: LLMServingABC,
                database_manager: DatabaseManager,
                num_generations: int = 10,
                difficulty_thresholds: list = [2, 5, 9],
                difficulty_labels: list = ['extra', 'hard', 'medium', 'easy']
            ):
        self.llm_serving = llm_serving
        self.database_manager = database_manager
        self.difficulty_config = {
            'thresholds': difficulty_thresholds,
            'labels': difficulty_labels
        }
        self.num_generations = num_generations
        self.timeout = 5.0  # Default timeout for SQL execution
        self.logger = get_logger()

        if self.num_generations <= self.difficulty_config["thresholds"][-1]:
            nearest_multiple = ((self.difficulty_config["thresholds"][-1] // 5) + 1) * 5
            self.logger.warning(f"num_generations is less than the last threshold, will be set to {nearest_multiple}")
            self.num_generations = nearest_multiple
        if len(self.difficulty_config['thresholds']) != len(self.difficulty_config['labels']) - 1:
            raise ValueError("Thresholds and labels configuration mismatch")

    @staticmethod
    def get_desc(lang):
        if lang == "zh":
            return (
                "让模型根据自然语言问题、数据库Schema和提示词，多次生成SQL，通过生成SQL的准确率，评估该问题对于模型的难度。\n\n"
                "输入参数：\n"
                "- input_db_id_key: 输入数据库ID列名\n"
                "- input_sql_key: 输入SQL列名\n"
                "- input_prompt_key: 输入prompt列名\n\n"
                "输出参数：\n"
                "- output_difficulty_key: 输出难度列名。模型请求失败或标准SQL执行失败、且可能影响难度时，"
                "分别记为 'response error' 和 'gold error'"
            )
        elif lang == "en":
            return (
                "This operator evaluates the difficulty of SQL generation for a question based on the accuracy of generated SQLs.\n\n"
                "Input parameters:\n"
                "- input_db_id_key: The name of the input database ID column\n"
                "- input_sql_key: The name of the input SQL column\n"
                "- input_prompt_key: The name of the input prompt column\n\n"
                "Output parameters:\n"
                "- output_difficulty_key: The name of the output difficulty column. It holds 'response error' or "
                "'gold error' if failed model requests or a failing gold SQL leave the difficulty open"
            )
        else:
            return "SQL execution difficulty evaluator for Text2SQL tasks."

    def check_column(self, dataframe):
        required_columns = [self.input_db_id_key, self.input_sql_key, self.input_prompt_key]
        missing_columns = [col for col in required_columns if col not in dataframe.columns]
        if missing_columns:
            raise ValueError(f"Missing required columns: {missing_columns}")
    
    @staticmethod
    def parse_response(response):
        pattern = r"```sql\s*(.*?)\s*```"

        sql_blocks = re.findall(pattern, response, re.DOTALL)

        if sql_blocks:
            last_sql = sql_blocks[-1].strip()
            return last_sql
        else:
            return ""

    @staticmethod
    def execute_model_batch(predicted_sqls_list, ground_truth_list, database_manager, db_ids, idxs, meta_time_out, logger):
        comparisons = []
        sql_mapping = {}

        comparison_idx = 0
        for i, (predicted_sqls, ground_truth, db_id, idx) in enumerate(zip(predicted_sqls_list, ground_truth_list, db_ids, idxs)):
            for j, predicted_sql in enumerate(predicted_sqls):
                if predicted_sql is None:  # The model request failed, so there is no SQL to run.
                    continue
                comparison = (db_id, predicted_sql, ground_truth)
                comparisons.append(comparison)
                sql_mapping[comparison_idx] = {
                    'original_idx': i,
                    'sql_idx': j,
                    'idx': idx,
                    'sql': predicted_sql
                }
                comparison_idx += 1

        try:
            batch_results = database_manager.batch_compare_queries(comparisons)
        except Exception as e:
            logger.error(f"Batch comparison failed: {e}")
            results = []
            for i, (predicted_sqls, _, _, idx) in enumerate(zip(predicted_sqls_list, ground_truth_list, db_ids, idxs)):
                result_data = []
                for predicted_sql in predicted_sqls:
                    result_data.append({'res': 0, 'sql': predicted_sql, 'error': 'batch_execution_failed'})
                results.append({"idx": idx, "cnt_true": -1, "results": result_data})
            return results

        results = {}
        for i, (predicted_sqls, _, _, idx) in enumerate(zip(predicted_sqls_list, ground_truth_list, db_ids, idxs)):
            results[i] = {
                "idx": idx,
                "cnt_true": 0,
                "cnt_no_response": sum(sql is None for sql in predicted_sqls),
                "cnt_gold_failed": 0,
                "results": [
                    {'res': 0, 'sql': None, 'error': 'No response from the model'} if sql is None else None
                    for sql in predicted_sqls
                ]
            }

        # Questions whose gold SQL ran for at least one reply.
        gold_ran = {
            sql_mapping[batch_idx]['original_idx']
            for batch_idx, comparison_result in enumerate(batch_results)
            if comparison_result['result2_success']
        }

        for batch_idx, comparison_result in enumerate(batch_results):
            original_idx = sql_mapping[batch_idx]['original_idx']
            sql_idx = sql_mapping[batch_idx]['sql_idx']

            if comparison_result['result1_success'] and comparison_result['result2_success']:
                res = 1 if comparison_result['equal'] else 0
                results[original_idx]['results'][sql_idx] = {
                    'res': res,
                    'sql': sql_mapping[batch_idx]['sql'],
                    'error': None
                }
                if res == 1:
                    results[original_idx]['cnt_true'] += 1
            else:
                error_msg = ""
                if not comparison_result['result1_success']:
                    error_msg += f"Predicted SQL failed; "
                if not comparison_result['result2_success']:
                    error_msg += f"Ground truth SQL failed"
                    # A reply without SQL is wrong whether or not the gold SQL ran this time.
                    if sql_mapping[batch_idx]['sql'] or original_idx not in gold_ran:
                        results[original_idx]['cnt_gold_failed'] += 1
                results[original_idx]['results'][sql_idx] = {
                    'res': 0,
                    'sql': sql_mapping[batch_idx]['sql'],
                    'error': error_msg
                }

        return [results[i] for i in sorted(results.keys())]

    def run_sqls_parallel(self, datas, database_manager, num_cpus, meta_time_out):
        # pbar = tqdm(total=len(datas), desc="Executing SQLs")
        exec_result = []

        predicted_sqls_list = []
        ground_truth_list = []
        db_ids = []
        idxs = []

        for i, data_pair in enumerate(datas):
            predicted_sqls = data_pair[self.output_predicted_sqls_key]
            ground_truth = data_pair[self.input_sql_key]
            db_id = data_pair[self.input_db_id_key].replace('\n', '')
            db_id = re.sub(r'[^A-Za-z0-9_]', '', db_id)

            predicted_sqls_list.append(predicted_sqls)
            ground_truth_list.append(ground_truth)
            db_ids.append(db_id)
            idxs.append(i)

        # batch_size = max(1, len(datas) // num_cpus) if num_cpus > 1 else len(datas)
        batch_size = len(datas)

        def process_batch(batch_data):
            batch_predicted_sqls, batch_ground_truth, batch_db_ids, batch_idxs = batch_data
            # Note: self.timeout is not defined, so I am removing it from the call
            return SQLExecutionClassifier.execute_model_batch(
                batch_predicted_sqls, batch_ground_truth, database_manager,
                batch_db_ids, batch_idxs, meta_time_out, self.logger
            )

        batches = []
        for i in range(0, len(datas), batch_size):
            end_idx = min(i + batch_size, len(datas))
            batch = (
                predicted_sqls_list[i:end_idx],
                ground_truth_list[i:end_idx],
                db_ids[i:end_idx],
                idxs[i:end_idx]
            )
            batches.append(batch)

        with ThreadPoolExecutor(max_workers=num_cpus) as executor:
            futures = [executor.submit(process_batch, batch) for batch in batches]

            for future in as_completed(futures):
                try:
                    batch_results = future.result()
                    exec_result.extend(batch_results)
                    # pbar.update(len(batch_results))
                except Exception as e:
                    self.logger.warning(f"Error in batch SQL execution: {e}")
                    # Add default results for failed batches to ensure all indices are covered
                    batch_idx = futures.index(future)
                    batch = batches[batch_idx]
                    batch_idxs = batch[3]  # Get the indices for this batch
                    for idx in batch_idxs:
                        exec_result.append({
                            "idx": idx,
                            "cnt_true": -1,
                            "results": []
                        })
                    # pbar.update(batch_size)

        # pbar.close()
        return exec_result

    def sort_results(self, list_of_dicts):
        # 增加对空列表的判断
        if not list_of_dicts:
            return []
        return sorted(list_of_dicts, key=lambda x: x['idx'])

    def report_statistics(self, dataframe: pd.DataFrame):
        # 增加对列是否存在的判断
        if self.output_difficulty_key not in dataframe.columns:
            self.logger.warning(f"Column '{self.output_difficulty_key}' not found in dataframe for reporting stats. Skipping.")
            return

        counts = dataframe[self.output_difficulty_key].value_counts()
        self.logger.info("SQL Difficulty Statistics")
        stats = [f"{difficulty.title()}: {counts.get(difficulty, 0)}" for difficulty in ['easy', 'medium', 'hard', 'extra']]
        self.logger.info(", ".join(stats))

    def classify_difficulty(self, score, no_response=0, gold_failed=0):
        """
        Label a question by its number of right SQLs.

        Replies that could not be checked are not wrong answers. If they could move the
        question to another label, name what went wrong instead of guessing.
        """
        if score == -1:
            return "gold error"
        unchecked = no_response + gold_failed
        if unchecked and self.classify_difficulty(score) != self.classify_difficulty(score + unchecked):
            return "gold error" if gold_failed else "response error"
        thresholds = self.difficulty_config['thresholds']
        labels = self.difficulty_config['labels']

        for i, threshold in enumerate(thresholds):
            if score <= threshold:
                return labels[i]
        return labels[-1]

    def run(self, storage: DataFlowStorage,
            input_db_id_key: str = "db_id",
            input_sql_key: str = "SQL",
            input_prompt_key: str = "prompt",
            output_difficulty_key: str = "sql_execution_difficulty"
        ):
        self.input_sql_key = input_sql_key
        self.input_prompt_key = input_prompt_key
        self.input_db_id_key = input_db_id_key
        self.output_difficulty_key = output_difficulty_key

        self.output_predicted_sqls_key = "_temp_predicted_sqls"
        self.output_cnt_true_key = "_temp_cnt_true"

        dataframe = storage.read("dataframe")
        self.check_column(dataframe)
        input_prompts = dataframe[self.input_prompt_key].tolist()

        self.logger.info(f"Processing {len(input_prompts)} questions, generating {self.num_generations} SQLs each...")
        prompts = [q for q in input_prompts for _ in range(self.num_generations)]
        responses = self.llm_serving.generate_from_input(prompts, system_prompt="You are a helpful assistant.")
        datas = dataframe.to_dict(orient='records')
        for i, data in enumerate(datas):
            start_idx = i * self.num_generations
            end_idx = start_idx + self.num_generations
            question_responses = responses[start_idx:end_idx]
            parsed_sqls = []
            for response in question_responses:
                if response is None:
                    parsed_sqls.append(None)
                elif response:
                    # Calling the static method correctly now
                    parsed_sql = SQLExecutionClassifier.parse_response(response)
                    parsed_sqls.append(parsed_sql)
                else:
                    parsed_sqls.append("")

            data[self.output_predicted_sqls_key] = parsed_sqls

        no_response = sum(sql is None for data in datas for sql in data[self.output_predicted_sqls_key])
        if no_response:
            self.logger.warning(f"{no_response} of {len(prompts)} model requests returned no response")

        exec_result = self.run_sqls_parallel(datas, self.database_manager,
                                            num_cpus=os.cpu_count(),
                                            meta_time_out=5.0)
        exec_result = self.sort_results(exec_result)

        for execres in exec_result:
            if execres is not None:
                idx = execres["idx"]
                cnt_true = execres["cnt_true"]
                datas[idx][self.output_difficulty_key] = self.classify_difficulty(
                    cnt_true, execres.get("cnt_no_response", 0), execres.get("cnt_gold_failed", 0)
                )
                datas[idx][self.output_cnt_true_key] = cnt_true

        for data in datas:
            data.pop(self.output_predicted_sqls_key, None)
            data.pop(self.output_cnt_true_key, None)

        dataframe = pd.DataFrame(datas)

        self.report_statistics(dataframe)

        if self.output_difficulty_key in dataframe.columns:
            difficulty_counts = dataframe[self.output_difficulty_key].value_counts()
            self.logger.info("\nDifficulty Distribution:")
            for difficulty in ['easy', 'medium', 'hard', 'extra', 'gold error', 'response error']:
                count = difficulty_counts.get(difficulty, 0)
                dataframe_len = len(dataframe) if dataframe is not None else 0
                if dataframe_len > 0:
                    percentage = count / dataframe_len * 100
                    self.logger.info(
                        f"  {difficulty}: {count} ({percentage:.1f}%)")
                else:
                    self.logger.info(f"  {difficulty}: {count} (0.0%)")
        else:
            self.logger.warning("Skipping difficulty distribution report because the column was not generated.")

        output_file = storage.write(dataframe)
        self.logger.info(f"Difficulty classification results saved to {output_file}")

        return [self.output_difficulty_key]
