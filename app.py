import gradio as gr
from transformers import AutoModelForCasualLM, AutoTokenizer
import torch

# Load the DialoGPT model and tokenizer
tokenizer = AutoTokenizer.from_pretrained("microsoft/DialogGPT-medium")
model = AutoModelForCasualLM.from_pretrained("microsoft/DialoGPT-medium")

# Chat history tracker
chat_history_ids = None

def chatbot_response(user_input, history=[]):
    # Encode new user input, append the chat history tokens
    new_input_ids = tokenizer.encode(user_input+tokenizer.eos_token,return_tensors='pt')

    # Append input to chat history (if any)
    bot_input_ids = torch.cat([history, new_input_ids], dim=-1) if history else new_input_ids

    # Generate response
    output_ids = model.generate(
        bot_input_ids,
        max_length=1000,
        pad_token_id=tokenizer.eos_token_id
    )

    # Decode the bot's reply
    reply = tokenizer.decode(output_ids[:, bot_input_ids.shape[-1]:][0], skip_special_tokens=True)

    # Return reply and full history
    return reply, output_ids

# Build the Gradio interface
with gr.Blocks() as demo:
    gr.Markdown("# Mini Chatbot\nType somthing below and chat with DaloGPT!")
    chatbot = gr.Chatbot()
    msg = gr.Textbox(label="Your message: ")
    state = gr.State()

    def respond(user_message, chat_history):
        bot_reply, new_history = chatbot_response(user_message, chat_history)
        chat_history = chat_history + [(user_message, bot_reply)]
        return chat_history, new_history


    msg.submit(respond, [msg, state], [chatbot, state])

# Run the app
if __name__ == "__main__":
    demo.launch()