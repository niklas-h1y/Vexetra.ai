const form = document.querySelector("#chat-form");
const input = document.querySelector("#prompt");
const send = document.querySelector("#send");
const messages = document.querySelector("#messages");
const welcome = document.querySelector("#welcome");
const statusLabel = document.querySelector("#status");

async function checkHealth() {
  try {
    const response = await fetch("/api/health");
    const health = await response.json();
    statusLabel.textContent = health.checkpoint_available
      ? "Model loaded on " + health.device
      : "Not trained yet";
  } catch {
    statusLabel.textContent = "API offline";
  }
}

function addMessage(role, text) {
  const item = document.createElement("div");
  item.className = "message " + role;
  item.textContent = text;
  messages.appendChild(item);
  item.scrollIntoView({ behavior: "smooth", block: "end" });
  return item;
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const prompt = input.value.trim();
  if (!prompt || send.disabled) return;
  welcome.hidden = true;
  addMessage("user", prompt);
  input.value = "";
  send.disabled = true;
  const pending = addMessage("assistant", "Thinking…");
  try {
    const response = await fetch("/api/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ prompt, max_new_tokens: 160, temperature: 0.8 })
    });
    const data = await response.json();
    if (!response.ok) throw new Error(data.detail || "Generation failed");
    pending.textContent = data.response || "(The model returned an empty response.)";
  } catch (error) {
    pending.textContent = "Vexetra isn't ready yet: " + error.message;
  } finally {
    send.disabled = false;
    input.focus();
    checkHealth();
  }
});

input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

checkHealth();
