from transformers import (
    Qwen3VLForConditionalGeneration,
    AutoProcessor
)


class CaptionGenerator:


    def __init__(self, model_path):

        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            model_path,
            dtype="auto",
            device_map="auto"
        )


        self.processor = AutoProcessor.from_pretrained(
            model_path
        )


    def generate(self, messages, max_new_tokens=None):


        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        )


        inputs = inputs.to(self.model.device)


        generate_kwargs = dict(inputs)
        if max_new_tokens is not None:
            generate_kwargs["max_new_tokens"] = max_new_tokens

        outputs = self.model.generate(**generate_kwargs)


        generated_ids = [
            out_ids[len(in_ids):]
            for in_ids,out_ids
            in zip(
                inputs.input_ids,
                outputs
            )
        ]


        caption = self.processor.batch_decode(
            generated_ids,
            skip_special_tokens=True
        )[0]


        return caption
