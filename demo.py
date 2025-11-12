import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch


# Загрузка модели и токенизатора
model_path = "model_sft/checkpoint-51760"

print("Загрузка модели...")
tokenizer = AutoTokenizer.from_pretrained(model_path)
model = AutoModelForCausalLM.from_pretrained(
    model_path, torch_dtype="auto", device_map="auto"
)
print("Модель загружена!")


def generate_response(user_message, max_tokens=256, temperature=0.7, top_p=0.9):
    # Формируем промпт
    prompt = f"<|user|>\n{user_message}\n<|assistant|>"

    # Токенизируем
    inputs = tokenizer(prompt, return_tensors="pt", truncation=True).to(model.device)

    # Генерируем ответ
    with torch.inference_mode():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_tokens,
            do_sample=True,
            top_p=top_p,
            temperature=temperature,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Декодируем результат
    response = tokenizer.decode(output_ids[0], skip_special_tokens=True)

    # Убираем промпт из ответа, оставляем только генерацию
    if "<|assistant|>" in response:
        response = response.split("<|assistant|>")[-1].strip()

    return response


# Создаем интерфейс Gradio
with gr.Blocks(title="Языковая модель") as demo:
    gr.Markdown("# Демо языковой модели")
    gr.Markdown("Задайте вопрос или начните диалог с моделью")

    with gr.Row():
        with gr.Column():
            user_input = gr.Textbox(
                label="Ваш вопрос", placeholder="Введите ваш вопрос здесь...", lines=3
            )

            with gr.Row():
                max_tokens = gr.Slider(
                    minimum=50, maximum=512, value=256, step=1, label="Максимум токенов"
                )
                temperature = gr.Slider(
                    minimum=0.1, maximum=2.0, value=0.7, step=0.1, label="Температура"
                )
                top_p = gr.Slider(
                    minimum=0.1, maximum=1.0, value=0.9, step=0.05, label="Top-p"
                )

            submit_btn = gr.Button("Отправить", variant="primary")
            clear_btn = gr.Button("Очистить")

        with gr.Column():
            output = gr.Textbox(label="Ответ модели", lines=10, interactive=False)

    # Примеры вопросов
    gr.Examples(
        examples=[
            ["Сколько планет в нашей солнечной системе?"],
            ["Расскажи стих"],
            ["Когда собирать крыжовник?"],
            ["Как быстро выучить новый язык?"],
            ["Объясни, что такое машинное обучение"],
        ],
        inputs=user_input,
    )

    # Обработчики событий
    submit_btn.click(
        fn=generate_response,
        inputs=[user_input, max_tokens, temperature, top_p],
        outputs=output,
    )

    clear_btn.click(fn=lambda: ("", ""), inputs=None, outputs=[user_input, output])

    user_input.submit(
        fn=generate_response,
        inputs=[user_input, max_tokens, temperature, top_p],
        outputs=output,
    )


if __name__ == "__main__":
    demo.launch(share=True, server_name="0.0.0.0", server_port=7860)
