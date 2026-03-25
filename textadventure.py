import os
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
import torch
import threading
from flask_socketio import SocketIO, emit
from flask import Flask, send_from_directory, abort
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer, BitsAndBytesConfig

model_name = "unsloth/llama-3.2-3b-instruct"
tokenizer = AutoTokenizer.from_pretrained(model_name)
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
)
model = AutoModelForCausalLM.from_pretrained(
    model_name, 
    device_map="auto",
    quantization_config=quantization_config
)

iprompt = """Welcome to AI text adventure! You will recieve 4 options, A-D, and you will have to choose one of these options.
Choose an option:
A) Start the game
B) Quit the game

User input: A

---

You wake up in the middle of the forest. You're groggy, thirsty, and hungry. You can barely keep your eyes open.
You have no clothing or items or posessions on you at all. You have to survive. It appears to be 6:32 PM. Night is soon.
There are other animals, crops, and a river nearby. There are no signs of civilization here.
However, the enviroment is very hostile. There are tons of parasites everywhere. This isn't a normal forest.
A dangerous species of leech lives here. The sleeping leech. When it grabs onto you, it knocks you unconscious with
it's sleep-inducing venom and steals all of your nutrients while you're out. Even worse, it numbs you when it grabs onto you,
so you can't feel it until it's too late.

What do you do?
A) Walk around the forest
B) Search for food
C) Walk to the river
D) Build tools from stones and sticks
---
"""
prompt = iprompt

app = Flask(__name__)
socketio = SocketIO(app)
app.config['SECRET_KEY'] = "YHGUIifyutadd"
WEB_FOLDER = os.path.join(app.root_path, "web")

@app.route("/")
def serve():
    return send_from_directory(WEB_FOLDER, "index.html")

@app.errorhandler(404)
def not_found(e):
    return "Oops! That file doesn't exist.", 404

@socketio.on("message")
def message(msg):
    global prompt
    global iprompt
    if msg == "/clear":
        prompt = iprompt
    else:
        prompt += f"\n\nUser input: {msg}\n\n---\n\n"
        inputs = tokenizer.encode(prompt, return_tensors="pt").to(model.device)
        if inputs.shape[1] > 900:
            inputs = inputs[:, -900:]
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        def gen():
            model.generate(
                inputs,
                streamer=streamer,
                no_repeat_ngram_size=3,
                do_sample=True,
                top_k=50,
                top_p=0.95,
                temperature=0.8,
                pad_token_id=tokenizer.eos_token_id,
                stop_strings=["---", "--", "User", "-", "`", "```"],
                tokenizer=tokenizer
            )
        threading.Thread(target=gen).start()
        resp = ""
        for tok in streamer:
            resp += tok
            emit("token", tok)
            socketio.sleep(0)
        prompt += resp
        emit("finish")

if __name__ == '__main__':
    socketio.run(app, port=5000)