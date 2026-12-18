from pathlib import Path


def load_prompt_text(prompt_file):

    return Path(prompt_file).read_text(
        encoding="utf-8"
    ).strip()


def build_caption_prompt(image_path, prompt_text):

    messages = [
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "image": image_path
                },
                {
                    "type": "text",
                    "text": prompt_text
                }
            ]
        }
    ]

    return messages
