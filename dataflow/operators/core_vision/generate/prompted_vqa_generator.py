from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow import get_logger

from dataflow.utils.storage import DataFlowStorage
from dataflow.core import OperatorABC
from dataflow.core import LLMServingABC

@OPERATOR_REGISTRY.register()
class PromptedVQAGenerator(OperatorABC):
    def __init__(self, llm_serving: LLMServingABC, system_prompt: str = "You are a helpful assistant."):
        self.logger = get_logger()
        self.llm_serving = llm_serving
        self.system_prompt = system_prompt
    
    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "该算子用于视觉问答生成，接收包含图像和问题的输入内容，使用大语言模型生成回答，"
                "并将生成的回答保存到数据框中。\n"
                "输入参数：\n"
                "- llm_serving：LLM服务对象，需实现LLMServingABC接口\n"
                "- system_prompt：系统提示词，用于定义模型行为，默认为'You are a helpful assistant.'\n"
                "- input_key：输入内容的字段名，默认为'raw_content'\n"
                "- output_key：输出生成内容的字段名，默认为'generated_content'\n"
                "输出参数：\n"
                "- 返回输出字段名，用于后续算子引用\n"
                "- 保留所有行，输入为空或缺失的行在回答列中写入空字符串"
            )
        elif lang == "en":
            return (
                "This operator generates visual question answering responses. It receives input content containing images and questions, "
                "uses a large language model to generate answers, and saves the generated answers to the dataframe.\n"
                "Input Parameters:\n"
                "- llm_serving: LLM serving object implementing LLMServingABC interface\n"
                "- system_prompt: System prompt to define model behavior, default is 'You are a helpful assistant.'\n"
                "- input_key: Field name for input content, default is 'raw_content'\n"
                "- output_key: Field name for output generated content, default is 'generated_content'\n\n"
                "Output Parameters:\n"
                "- Returns output field name for subsequent operator reference\n"
                "- Keeps all rows and writes an empty answer for empty or missing inputs"
            )
        else:
            return (
                "PromptedVQAGenerator processes visual questions and generates answers using a large language model."
            )
    
    def run(self, storage: DataFlowStorage, input_key: str = "raw_content", output_key: str = "generated_content"):
        self.input_key, self.output_key = input_key, output_key
        self.logger.info("Running Prompted VQA Generator...")

        dataframe = storage.read('dataframe')
        self.logger.info(f"Loading, number of rows: {len(dataframe)}")

        answers = [""] * len(dataframe)
        if len(dataframe):
            # Preserve row positions even when index labels are repeated or non-contiguous.
            paths = dataframe[self.input_key].reset_index(drop=True).dropna()
            paths = paths[paths.astype(bool)]
            if not paths.empty:
                responses = self.llm_serving.generate_from_input(paths.tolist(), self.system_prompt)
                if not isinstance(responses, (list, tuple)):
                    raise TypeError("generate_from_input must return a list or tuple of answers")
                if len(responses) != len(paths):
                    raise RuntimeError(
                        f"Response count mismatch: expected {len(paths)}, got {len(responses)}"
                    )
                for position, response in zip(paths.index, responses):
                    answers[position] = response

        dataframe[self.output_key] = answers
        output_file = storage.write(dataframe)
        self.logger.info(f"Saving to {output_file}")
        self.logger.info("Prompted VQA Generator done")
        return output_key
