import { CreateMLCEngine } from "https://esm.run/@mlc-ai/web-llm";

const MODEL_ID = "Qwen3-1.7B-q4f16_1-MLC";
const form = document.querySelector("#chat-form");
const input = document.querySelector("#prompt");
const send = document.querySelector("#send");
const messagesEl = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const statusLabel = document.querySelector("#status");

let engine = null;
let loadingPromise = null;
const conversation = [];

function setStatus(text) {
  statusLabel.textContent = text;
}

function addMessage(role, text = "") {
  const item = document.createElement("div");
  item.className = "message " + role;
  item.textContent = text;
  messagesEl.appendChild(item);
  item.scrollIntoView({ behavior: "smooth", block: "end" });
  return item;
}

async function getEngine() {
  if (engine) return engine;
  if (loadingPromise) return loadingPromise;

  if (!("gpu" in navigator)) {
    throw new Error("WebGPU is not available in this browser. Try a recent version of Chrome or Edge on a device with WebGPU support.");
  }

  loadingPromise = CreateMLCEngine(MODEL_ID, {
    initProgressCallback: (progress) => {
      const percent = Math.round((progress.progress || 0) * 100);
      setStatus(progress.text || `Downloading Qwen3… ${percent}%`);
    }
  }).then((createdEngine) => {
    engine = createdEngine;
    setStatus("Qwen3 1.7B ready · On-device");
    return engine;
  }).catch((error) => {
    loadingPromise = null;
    setStatus("Model failed to load");
    throw error;
  });

  return loadingPromise;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = input.value.trim();
  if (!prompt || send.disabled) return;

  welcome.hidden = true;
  addMessage("user", prompt);
  conversation.push({ role: "user", content: prompt });
  input.value = "";
  send.disabled = true;
  input.disabled = true;

  const responseEl = addMessage("assistant", "");
  try {
    const localEngine = await getEngine();
    setStatus("Qwen3 is thinking…");

    const stream = await localEngine.chat.completions.create({
      messages: [
        { role: "system", content: "You are Vexetra, a helpful, clear, thoughtful AI assistant. Answer naturally and accurately." },
        ...conversation
      ],
      temperature: 0.7,
      max_tokens: 512,
      stream: true
    });

    let answer = "";
    for await (const chunk of stream) {
      answer += chunk.choices?.[0]?.delta?.content || "";
      responseEl.textContent = answer || " ";
      responseEl.scrollIntoView({ behavior: "smooth", block: "end" });
    }
    if (!answer.trim()) answer = "I couldn't generate a response. Please try again.";
    responseEl.textContent = answer;
    conversation.push({ role: "assistant", content: answer });
    setStatus("Qwen3 1.7B ready · On-device");
  } catch (error) {
    responseEl.textContent = "Vexetra couldn't start: " + error.message;
    setStatus("Ready to retry");
    if (conversation.at(-1)?.role === "user") conversation.pop();
  } finally {
    send.disabled = false;
    input.disabled = false;
    input.focus();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

setStatus("Qwen3 1.7B · Not loaded yet");
