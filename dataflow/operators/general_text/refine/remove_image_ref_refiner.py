import re
from tqdm import tqdm
from dataflow import get_logger
from dataflow.core import OperatorABC
from dataflow.utils.storage import DataFlowStorage
from dataflow.utils.registry import OPERATOR_REGISTRY

@OPERATOR_REGISTRY.register()
class RemoveImageRefsRefiner(OperatorABC):
    def __init__(self):
        self.logger = get_logger()
        image_start = r'(?<!\\)!\[\]\(images/'
        image_ext = r'\.(?i:jpe?g|png|gif|webp|bmp|svg|tiff?|avif)'
        # 只匹配路径字符、转义括号和单层括号，避免跨过正文或相邻链接。
        image_path = r'(?:[\w./@+-]|\\[()]|\([\w.-]+\))+'
        self.image_pattern = re.compile(
            rf'{image_start}{image_path}{image_ext}(?:[ \t]+"[^"\\\r\n]*")?\)|'
            # 仅在文本首尾清理被切分的哈希图片引用
            rf'{image_start}[0-9a-fA-F]+\Z|'
            rf'^[0-9a-fA-F]{{16,}}{image_ext}\)'
        )
        self.logger.info(f"Initializing {self.__class__.__name__} ...")

    @staticmethod
    def get_desc(lang: str = "zh"):
        if lang == "zh":
            return (
                "移除本地 Markdown 图片占位符和哈希图片引用残片，保留图注和正文中的图号。\n"
                "输入参数：\n"
                "- 无初始化参数\n"
                "运行参数：\n"
                "- input_key：输入文本字段名\n"
                "输出参数：\n"
                "- 处理后的DataFrame，包含去除图片引用的文本\n"
                "- 返回包含输入字段名的列表，用于后续算子引用"
            )
        elif lang == "en":
            return (
                "Removes local Markdown image placeholders and truncated hash-based image references. Preserves captions and figure numbers.\n"
                "Input Parameters:\n"
                "- No initialization parameters\n"
                "Runtime Parameters:\n"
                "- input_key: Input text field name\n"
                "Output Parameters:\n"
                "- Processed DataFrame containing text with image references removed\n"
                "- List containing input field name for subsequent operator reference"
            )
        else:
            return "Removes image reference formats from text using regular expressions."

    def run(self, storage: DataFlowStorage, input_key: str):
        self.input_key = input_key
        dataframe = storage.read("dataframe")
        self.logger.info(f"Running {self.__class__.__name__} with input_key = {self.input_key}...")
        numbers = 0
        refined_data = []
        for item in tqdm(dataframe[self.input_key], desc=f"Implementing {self.__class__.__name__}"):
            if not isinstance(item, str):
                refined_data.append(item)
                continue
            modified = False
            original_text = item
            cleaned_text = self.image_pattern.sub('', original_text)
            
            if original_text != cleaned_text:
                item = cleaned_text
                modified = True
                # 调试日志：显示修改前后的对比
                self.logger.debug(f"Modified text for key '{self.input_key}':")
                self.logger.debug(f"Original: {original_text[:100]}...")
                self.logger.debug(f"Refined : {cleaned_text[:100]}...")

            refined_data.append(item)
            if modified:
                numbers += 1
                self.logger.debug(f"Item modified, total modified so far: {numbers}")
        self.logger.info(f"Refining Complete. Total modified items: {numbers}")
        dataframe[self.input_key] = refined_data
        output_file = storage.write(dataframe)
        return [self.input_key]
