/**
 * Prompt library: lists the user prompts in the chat and renders a clickable title for each.
 * Selecting a title scrolls the chat to that message. The list is rebuilt when the chat's message
 * list changes (direct children only, so streamed tokens do not trigger a rebuild).
 */

const TITLE_CHARS = 60;
const ITEM_CLASS = "prompt-library-item";

let nextMessageId = 1;

/** Gives a message element a stable id when it has none, so the prompt list can scroll to it. */
export function ensureMessageId(item: HTMLElement): string {
  if (!item.id) {
    item.id = `chat-msg-${nextMessageId}`;
    nextMessageId++;
  }
  return item.id;
}

/** Shortens a prompt to one line for the sidebar. */
export function promptTitle(text: string): string {
  const oneLine = text.replace(/\s+/g, " ").trim();
  if (oneLine.length <= TITLE_CHARS) {
    return oneLine;
  }
  return `${oneLine.slice(0, TITLE_CHARS - 1)}…`;
}

/** Scrolls the chat so the message with `id` is in view. Returns false when it is not present. */
export function scrollToMessage(list: HTMLElement, id: string): boolean {
  const target = document.getElementById(id);
  if (!target || !list.contains(target)) {
    return false;
  }
  target.scrollIntoView({ behavior: "smooth", block: "center" });
  return true;
}

export class PromptLibrary {
  private readonly root: HTMLElement;
  private readonly chatList: HTMLElement;
  private readonly observer: MutationObserver;

  constructor(root: HTMLElement, chatList: HTMLElement) {
    this.root = root;
    this.chatList = chatList;
    this.observer = new MutationObserver(() => {
      this.render();
    });
    this.observer.observe(chatList, { childList: true, subtree: true });
    this.render();
  }

  /** Rebuilds the prompt buttons from the user messages currently in the chat. */
  render(): void {
    const items = Array.from(this.chatList.querySelectorAll<HTMLElement>('.chat-message[data-role="user"]'));
    this.root.replaceChildren();
    for (const item of items) {
      const id = ensureMessageId(item);
      const button = document.createElement("button");
      button.type = "button";
      button.className = ITEM_CLASS;
      button.textContent = promptTitle(item.textContent ?? "");
      button.addEventListener("click", () => {
        scrollToMessage(this.chatList, id);
      });
      this.root.appendChild(button);
    }
  }

  /** Stops observing the chat list. */
  dispose(): void {
    this.observer.disconnect();
  }
}
