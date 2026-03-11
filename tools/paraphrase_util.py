from transformers import pipeline


class ParaphraseUtil:
    def __init__(self, rephrase_type="rephrase"):
        # if rephrase_type == "rephrase":
        #     self.model_pipe = pipeline("text-generation",
        #                                model="TinyLlama/TinyLlama-1.1B-Chat-v1.0", max_new_tokens=30)
        #     self.res_column = 'generated_text'
        if rephrase_type == "summarization":
            self.model_pipe = pipeline("summarization", model="Falconsai/text_summarization", max_length=20,
                                       min_length=5)
            self.res_column = 'summary_text'
        else:
            raise ValueError(f"Unimplemented rephrase type: {rephrase_type}")

    def rephrase(self, original_text: str):
        new_text = self.model_pipe(original_text)[0][self.res_column]
        return new_text

    def rephrase_a_list(self, original_texts: str):
        new_texts = self.model_pipe(original_texts)[0][self.res_column]
        return new_texts

