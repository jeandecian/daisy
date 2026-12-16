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
  bindChatControls(rollbackDismiss, form);

  const online = await initChat(chatDom);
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

void init();
