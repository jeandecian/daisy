/**
 * Daisy frontend entry point. Wires the layout, the chat window, the chat controller, the prompt
 * library, and the session sidebar. Chat logic lives in chat_controller.ts.
 */

import { ChatWindow } from "./components/ChatWindow";
import { PromptLibrary } from "./components/PromptLibrary";
import {
  appendHistoryMessage,
  bindChatControls,
  clearChat,
  currentConnection,
  initChat,
  isBusy,
  setStatus,
} from "./chat_controller";
import { layoutElements } from "./layout";
import { initSessions } from "./sessions";

function requireEl<T extends HTMLElement>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Missing required element: ${selector}`);
  }
  return el;
}

/**
 * Reports a startup failure. The header status is set only when the chat controller is ready, and
 * the placeholder shows the message in every case so a failed start is never silent.
 */
function reportStartupError(error: unknown): void {
  const message = error instanceof Error ? error.message : String(error);
  console.error("Daisy failed to start", error);
  try {
    setStatus("error", message);
  } catch {
    // The chat controller was not initialised, so there is no status element to update yet.
  }
  const placeholder = document.querySelector<HTMLElement>("#chat-placeholder");
  if (placeholder) {
    placeholder.hidden = false;
    placeholder.textContent = `Daisy failed to start: ${message}`;
  }
}

async function init(): Promise<void> {
  const app = requireEl<HTMLElement>("#app");
  const layout = layoutElements();
  const chatWindow = new ChatWindow(layout.chatList, layout.chatPlaceholder);
  const chatDom = {
    list: layout.chatList,
    chatWindow,
    input: requireEl<HTMLTextAreaElement>("#chat-input"),
    sendButton: requireEl<HTMLButtonElement>("#chat-send"),
    reloadButton: requireEl<HTMLButtonElement>("#sidecar-reload"),
    statusEl: requireEl<HTMLElement>("#sidecar-status"),
    rollbackBanner: requireEl<HTMLElement>("#rollback-banner"),
    rollbackText: requireEl<HTMLElement>("#rollback-banner-text"),
  };
  const form = requireEl<HTMLFormElement>("#chat-form");
  const rollbackDismiss = requireEl<HTMLButtonElement>("#rollback-banner-dismiss");
  const toggle = requireEl<HTMLButtonElement>("#artifact-toggle");

  new PromptLibrary(layout.promptList, layout.chatList);

  // initChat sets the controller's DOM references, so it must run before the controls are bound.
  const online = await initChat(chatDom);
  bindChatControls(rollbackDismiss, form);

  if (online) {
    void initSessions({
      getConnection: currentConnection,
      isBusy,
      clearChat,
      appendMessage: (msg) => {
        appendHistoryMessage(msg);
      },
    });
  }

  toggle.addEventListener("click", () => {
    const collapsed = app.dataset.collapsed !== "true";
    app.dataset.collapsed = collapsed ? "true" : "false";
    toggle.setAttribute("aria-expanded", collapsed ? "false" : "true");
    toggle.textContent = collapsed ? "Expand" : "Collapse";
  });
  app.dataset.ready = "true";
}

init().catch(reportStartupError);
