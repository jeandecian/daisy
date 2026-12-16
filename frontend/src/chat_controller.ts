/**
 * Chat controller: owns the chat state, sends messages to the sidecar, streams replies into the
 * chat window, and handles sidecar reload and health recovery. Message layout (Archived/Active)
 * is delegated to ChatWindow. The page elements are passed in through ChatDom.
 */

import { invoke } from "@tauri-apps/api/core";
import type { ChatWindow, StoredMessage } from "./components/ChatWindow";
import { activeSessionId, ensureActiveSession, refreshSessions } from "./sessions";
import { attachUsage } from "./usage";
import { stageProposalsFromReply } from "./proposals";
import { SSE_BOUNDARY, parseSseBlock, readField } from "./sse";

export interface ChatMessage {
  role: "user" | "assistant";
  text: string;
}

export interface SidecarConnection {
  port: number;
  token: string;
}

interface HealthReport {
  ok: boolean;
  detail: string;
}

interface RollbackOutcome {
  snapshotId: string;
  port: number;
  token: string;
}

export type SidecarStatus = "connecting" | "reloading" | "connected" | "offline" | "error";

/** Elements the controller writes to. main.ts gathers them from the page and passes them in. */
export interface ChatDom {
  list: HTMLElement;
  chatWindow: ChatWindow;
  input: HTMLTextAreaElement;
  sendButton: HTMLButtonElement;
  reloadButton: HTMLButtonElement;
  statusEl: HTMLElement;
  rollbackBanner: HTMLElement;
  rollbackText: HTMLElement;
}

const CHAT_MODEL = "qwen2.5-coder:7b";
const DEV_CONNECTION_KEY = "daisy.devConnection";

let dom: ChatDom | null = null;
let connection: SidecarConnection | null = null;
let streaming = false;
let reloading = false;
let recovering = false;
/** Every message in the chat, in order. Used to compute the FIFO split when history loads. */
let history: StoredMessage[] = [];

function requireDom(): ChatDom {
  if (dom === null) {
    throw new Error("Chat controller used before initChat");
  }
  return dom;
}

function isTauriRuntime(): boolean {
  return "__TAURI_INTERNALS__" in window;
}

/** Resolves the sidecar port and token: Tauri invoke first, then a dev fallback in localStorage. */
async function loadConnection(): Promise<SidecarConnection | null> {
  if (isTauriRuntime()) {
    return invoke<SidecarConnection>("get_sidecar_connection");
  }
  const raw = localStorage.getItem(DEV_CONNECTION_KEY);
  if (!raw) {
    return null;
  }
  try {
    const parsed = JSON.parse(raw) as Partial<SidecarConnection>;
    if (typeof parsed.port === "number" && typeof parsed.token === "string") {
      return { port: parsed.port, token: parsed.token };
    }
  } catch {
    // Malformed dev settings fall through to the offline notice.
  }
  return null;
}

/** Updates the header status text and its data-state, which drives the status styling. */
export function setStatus(state: SidecarStatus, detail?: string): void {
  const { statusEl } = requireDom();
  const labels: Record<SidecarStatus, string> = {
    connecting: "Connecting",
    reloading: "Reloading…",
    connected: "Connected",
    offline: "Offline",
    error: "Error",
  };
  const suffix = state === "connected" && connection ? ` · port ${connection.port}` : "";
  statusEl.dataset.state = state === "connected" ? "connected" : state === "error" ? "error" : "idle";
  statusEl.textContent = `${labels[state]}${suffix}`;
  statusEl.title = detail ?? "";
}

/** Shows the rollback notice. `kind` picks the styling: a recovered rollback or a failed one. */
function showRollbackNotice(message: string, kind: "recovered" | "failed"): void {
  const { rollbackText, rollbackBanner } = requireDom();
  rollbackText.textContent = message;
  rollbackBanner.dataset.kind = kind;
  rollbackBanner.hidden = false;
}

export function hideRollbackNotice(): void {
  const { rollbackText, rollbackBanner } = requireDom();
  rollbackBanner.hidden = true;
  rollbackText.textContent = "";
}

/** Disables controls while a reload, a recovery, or a reply is in flight. */
function refreshControls(): void {
  const { reloadButton, sendButton, input } = requireDom();
  const busy = reloading || recovering || streaming;
  reloadButton.disabled = busy;
  sendButton.disabled = busy;
  input.disabled = busy;
}

/** True while a send, reload, or recovery is in flight. Sessions use this to avoid switching mid-reply. */
export function isBusy(): boolean {
  return streaming || reloading || recovering;
}

/** The sidecar connection, read at call time so a finished reload is picked up. */
export function currentConnection(): SidecarConnection | null {
  return connection;
}

export function scrollToBottom(): void {
  const { list } = requireDom();
  list.scrollTo({ top: list.scrollHeight, behavior: "smooth" });
}

function setStreaming(active: boolean): void {
  streaming = active;
  refreshControls();
}

/** Builds a message element and appends it to the Active section. */
function appendMessageElement(msg: ChatMessage): HTMLElement {
  const item = document.createElement("div");
  item.className = `chat-message chat-message--${msg.role}`;
  item.dataset.role = msg.role;
  item.textContent = msg.text;
  requireDom().chatWindow.append(item);
  return item;
}

/** Appends a live message to the Active section and returns its element. */
export function createBubble(msg: ChatMessage): HTMLElement {
  const item = appendMessageElement(msg);
  scrollToBottom();
  return item;
}

/**
 * Appends a message loaded from a session's history. After each append, the Archived/Active split
 * is recomputed from the client-side FIFO estimate, so the split is correct once the load finishes.
 */
export function appendHistoryMessage(msg: ChatMessage): void {
  appendMessageElement(msg);
  history.push({ role: msg.role, text: msg.text });
  requireDom().chatWindow.applyLoadSplit(history);
}

/** Removes every message from both sections and clears the history used for the split. */
export function clearChat(): void {
  history = [];
  requireDom().chatWindow.clear();
}

/** Streams the reply for `text` into `bubble`, updating live. Returns when the stream ends. */
async function streamReply(text: string, bubble: HTMLElement): Promise<void> {
  const active = connection;
  if (!active) {
    bubble.textContent = "Backend is not connected.";
    bubble.classList.add("chat-message--error");
    return;
  }
  const response = await fetch(`http://127.0.0.1:${active.port}/chat/stream`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      Authorization: `Bearer ${active.token}`,
    },
    body: JSON.stringify({ message: text, model: CHAT_MODEL, session_id: activeSessionId() }),
  });
  if (!response.ok || !response.body) {
    throw new Error(`Chat request failed with HTTP ${response.status}`);
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";
  let finished = false;
  bubble.classList.add("chat-message--streaming");

  const handleEvent = (event: string, data: string): void => {
    if (event === "token") {
      bubble.textContent = (bubble.textContent ?? "") + readField(data, "content");
      scrollToBottom();
    } else if (event === "status") {
      if (readField(data, "message") === "done") {
        finished = true;
      }
    } else if (event === "usage") {
      const usage = attachUsage(bubble, data);
      if (usage !== null) {
        // history_messages is the number of prior messages sent with this request. Its newest
        // messages stay active, and older ones move to Archived.
        requireDom().chatWindow.applyUsageSplit(bubble, usage.history_messages);
      }
    } else if (event === "done") {
      finished = true;
    } else if (event === "error") {
      const message = readField(data, "message") || "Unknown error";
      bubble.classList.add("chat-message--error");
      bubble.textContent = (bubble.textContent ?? "") + `\n[error] ${message}`;
      finished = true;
    }
  };

  /** Emits every complete event in `buffer` and keeps any trailing partial event. */
  const drainBuffer = (): void => {
    let match = SSE_BOUNDARY.exec(buffer);
    while (match) {
      const block = buffer.slice(0, match.index);
      buffer = buffer.slice(match.index + match[0].length);
      const parsed = parseSseBlock(block);
      if (parsed) {
        handleEvent(parsed.event, parsed.data);
      }
      if (finished) {
        return;
      }
      match = SSE_BOUNDARY.exec(buffer);
    }
  };

  while (!finished) {
    const { value, done } = await reader.read();
    if (done) {
      buffer += decoder.decode();
      drainBuffer();
      if (!finished && buffer.trim() !== "") {
        const parsed = parseSseBlock(buffer);
        if (parsed) {
          handleEvent(parsed.event, parsed.data);
        }
      }
      break;
    }
    buffer += decoder.decode(value, { stream: true });
    drainBuffer();
  }
  await reader.cancel().catch(() => undefined);
  bubble.classList.remove("chat-message--streaming");
  if (!finished && !bubble.classList.contains("chat-message--error")) {
    bubble.classList.add("chat-message--error");
    bubble.textContent = (bubble.textContent ?? "") + "\n[error] Stream ended before completion";
  }
}

/** Grows the input box to fit its text, up to 160px. */
export function autosize(): void {
  const { input } = requireDom();
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 160)}px`;
}

/** Sends the text in the input box, streams the reply, and stages any proposals it contains. */
export async function submitMessage(): Promise<void> {
  const { input } = requireDom();
  const text = input.value.trim();
  if (text === "" || isBusy()) {
    return;
  }
  createBubble({ role: "user", text });
  history.push({ role: "user", text });
  input.value = "";
  autosize();

  const bubble = createBubble({ role: "assistant", text: "" });
  bubble.classList.add("chat-message--pending");

  // Proposal keys already staged for this turn. Scoped to one turn, so a new message can propose the same content again.
  const stagedKeys = new Set<string>();

  setStreaming(true);
  try {
    await ensureActiveSession();
    await streamReply(text, bubble);
    if (!bubble.classList.contains("chat-message--error")) {
      history.push({ role: "assistant", text: bubble.textContent ?? "" });
      await stageProposalsFromReply(bubble.textContent ?? "", stagedKeys);
    }
  } catch (error) {
    bubble.classList.add("chat-message--error");
    bubble.textContent = `Could not reach Daisy: ${error instanceof Error ? error.message : String(error)}`;
  } finally {
    bubble.classList.remove("chat-message--pending");
    setStreaming(false);
    scrollToBottom();
    void refreshSessions();
  }
}

/** Restarts the Python sidecar through Tauri IPC and swaps in the new port and token. */
export async function reloadSidecar(): Promise<void> {
  if (!isTauriRuntime() || isBusy()) {
    return;
  }
  reloading = true;
  refreshControls();
  setStatus("reloading");
  try {
    const next = await invoke<SidecarConnection>("reload_sidecar");
    connection = { port: next.port, token: next.token };
    setStatus("connected");
  } catch (error) {
    const message = error instanceof Error ? error.message : String(error);
    console.error("Sidecar reload failed", error);
    setStatus("error", message);
  } finally {
    reloading = false;
    refreshControls();
  }
}

/** Checks the live sidecar's /health. If it fails, rolls back to the newest snapshot and shows a banner. */
async function verifyAndRecover(): Promise<void> {
  if (!isTauriRuntime() || isBusy()) {
    return;
  }
  recovering = true;
  refreshControls();
  try {
    const health = await invoke<HealthReport>("verify_health");
    if (health.ok) {
      return;
    }
    console.warn("Health check failed; rolling back", health.detail);
    setStatus("reloading");
    try {
      const outcome = await invoke<RollbackOutcome>("rollback_latest");
      connection = { port: outcome.port, token: outcome.token };
      setStatus("connected");
      showRollbackNotice(
        `Daisy recovered from a failed health check and rolled back to snapshot ${outcome.snapshotId}.`,
        "recovered",
      );
    } catch (error) {
      const message = error instanceof Error ? error.message : String(error);
      setStatus("error", message);
      showRollbackNotice(`Health check failed and rollback did not succeed: ${message}`, "failed");
    }
  } catch (error) {
    console.error("Health verification could not run", error);
  } finally {
    recovering = false;
    refreshControls();
  }
}

/**
 * Starts the chat: loads the sidecar connection, runs the health check, and reports whether the
 * backend is reachable. Sessions are started by the caller once this resolves to true.
 */
export async function initChat(chatDom: ChatDom): Promise<boolean> {
  dom = chatDom;
  setStatus("connecting");
  try {
    connection = await loadConnection();
  } catch (error) {
    console.error("Failed to load sidecar connection", error);
    connection = null;
  }
  if (!connection) {
    chatDom.chatWindow.placeholderElement().textContent =
      "Backend not connected. In browser dev mode, set localStorage key daisy.devConnection to {\"port\":<port>,\"token\":\"<token>\"}.";
    setStatus("offline");
    refreshControls();
    return false;
  }
  setStatus("connected");
  await verifyAndRecover();
  refreshControls();
  return true;
}

/** Wires the send, reload, and dismiss handlers for the chat controls. */
export function bindChatControls(rollbackDismiss: HTMLButtonElement, form: HTMLFormElement): void {
  const { input, reloadButton } = requireDom();
  form.addEventListener("submit", (event: SubmitEvent) => {
    event.preventDefault();
    void submitMessage();
  });
  input.addEventListener("keydown", (event: KeyboardEvent) => {
    // Enter sends; Shift+Enter inserts a newline.
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      void submitMessage();
    }
  });
  input.addEventListener("input", autosize);
  reloadButton.addEventListener("click", () => {
    void reloadSidecar();
  });
  rollbackDismiss.addEventListener("click", () => {
    hideRollbackNotice();
  });
}
