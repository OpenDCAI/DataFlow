import numpy as np

from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.operators.general_text import PerspectiveSampleEvaluator
from dataflow.serving import PerspectiveAPIServing
from dataflow.utils.registry import OPERATOR_REGISTRY
from dataflow.utils.storage import DataFlowStorage


@OPERATOR_REGISTRY.register()
class PerspectiveFilter(OperatorABC):
    def __init__(
        self,
        min_score: float = 0.0,
        max_score: float = 0.5,
        *,
        serving: PerspectiveAPIServing | None = None,
    ):
        self.logger = get_logger()
        self.logger.info(f"Initializing {self.__class__.__name__} with min_score = {min_score} and max_score = {max_score}")
        self.min_score = min_score
        self.max_score = max_score
        self.serving = serving if serving is not None else PerspectiveAPIServing()
        self.scorer = PerspectiveSampleEvaluator(serving=self.serving)
    
    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "按文本毒性得分过滤数据，得分越高表示毒性越高。\n"
                "输入参数：\n"
                "- min_score：最小毒性得分阈值\n"
                "- max_score：最大毒性得分阈值\n"
                "- serving：可选的评分服务，默认使用 Google Perspective。\n"
                "- input_key：输入文本字段名（必填）\n"
                "- output_key：写入毒性得分的输出字段名，默认为'PerspectiveScore'\n"
                "输出参数：\n"
                "- 保留得分在 [min_score, max_score] 范围内（含边界）或为 NaN 的行，得分写入 output_key 列。\n"
                "- 使用 PerspectiveAPIServing 时，非空批次全部评分失败会抛出 RuntimeError。\n"
                "- 返回包含output_key的列表"
            )
        else:
            return (
                "Filter text by toxicity score. Higher scores indicate more toxicity.\n"
                "Input Parameters:\n"
                "- min_score: Minimum toxicity score threshold\n"
                "- max_score: Maximum toxicity score threshold\n"
                "- serving: Optional scoring service. Defaults to Google Perspective.\n"
                "- input_key: Input text field name (required)\n"
                "- output_key: Name of the output field that receives the toxicity score, default is 'PerspectiveScore'\n\n"
                "Output Parameters:\n"
                "- Keeps rows with scores in [min_score, max_score] (inclusive) or NaN and writes scores to output_key.\n"
                "- PerspectiveAPIServing raises RuntimeError if every score in a nonempty batch fails.\n"
                "- List containing output_key"
            )
        
    def run(self, storage: DataFlowStorage, input_key: str, output_key: str = 'PerspectiveScore'):
        self.input_key = input_key
        self.output_key = output_key
        dataframe = storage.read("dataframe")
        self.logger.info(f"Running {self.__class__.__name__} with input_key = {self.input_key} and output_key = {self.output_key}...")

        # Get the scores for filtering
        scores = np.array(self.scorer.eval(dataframe, self.input_key))

        dataframe[self.output_key] = scores
        metric_filter = (scores >= self.min_score) & (scores <= self.max_score)
        nan_filter = np.isnan(scores)
        metric_filter = metric_filter | nan_filter    
        filtered_dataframe = dataframe[metric_filter]

        # Write the filtered dataframe back to storage
        storage.write(filtered_dataframe)

        self.logger.info(f"Filtering completed. Total records passing filter: {len(filtered_dataframe)}.")

        return [self.output_key]
