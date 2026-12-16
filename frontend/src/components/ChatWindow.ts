/**
 * Chat window sections. Messages are split into an "Archived" section (top) and an "Active"
 * section (bottom). The archived count is how many of the oldest messages are outside the model's
 * context window. On load it comes from a client-side FIFO estimate. During live streaming it
 * comes from the `history_messages` count in the usage event.
 */

const ARCHIVED_CLASS = "chat-section--archived";
const ACTIVE_CLASS = "chat-section--active";
const MESSAGE_CLASS = "chat-message";
const CHARS_PER_TOKEN = 4;
const MESSAGE_OVERHEAD_TOKENS = 4;
const REPLY_RESERVE_DIVISOR = 4;
/** Matches DEFAULT_NUM_CTX in backend/src/daisy/schema.py. */
export const DEFAULT_NUM_CTX = 4096;

export interface StoredMessage {
  role: "user" | "assistant";
  text: string;
}

/** Rough token estimate from character count. */
export function estimateTokens(text: string): number {
  return Math.ceil(text.length / CHARS_PER_TOKEN);
}

/**
 * Client-side FIFO estimate for an initial load. Walks from the newest message toward the oldest
 * and keeps each one while it fits the budget (the window less a reply reserve). Returns how many
 * of the newest messages are active. The system prompt is not known on load, so this is an estimate.
 */
export function activeCountForLoad(messages: StoredMessage[], numCtx: number = DEFAULT_NUM_CTX): number {
  let budget = numCtx - Math.floor(numCtx / REPLY_RESERVE_DIVISOR);
  let kept = 0;
  for (let i = messages.length - 1; i >= 0; i--) {
    const message = messages[i];
    if (message === undefined) {
      break;
    }
    const cost = estimateTokens(message.text) + MESSAGE_OVERHEAD_TOKENS;
    if (cost > budget) {
      break;
    }
    budget -= cost;
    kept++;
  }
  return kept;
}

export class ChatWindow {
  private readonly list: HTMLElement;
  private readonly placeholder: HTMLElement;
  private readonly archived: HTMLElement;
  private readonly active: HTMLElement;

  /**
   * Takes the chat list and placeholder from the page. The two sections are created here and
   * appended to the list.
   */
  constructor(list: HTMLElement, placeholder: HTMLElement) {
    this.list = list;
    this.placeholder = placeholder;
    this.archived = this.makeSection(ARCHIVED_CLASS, "Archived");
    this.active = this.makeSection(ACTIVE_CLASS, "Active");
    this.archived.hidden = true;
    this.list.append(this.archived, this.active);
  }

  private makeSection(className: string, label: string): HTMLElement {
    const section = document.createElement("section");
    section.className = `chat-section ${className}`;
    const header = document.createElement("h2");
    header.className = "chat-section-header";
    header.textContent = label;
    section.appendChild(header);
    return section;
  }

  /** The placeholder element, so the controller can change its text. */
  placeholderElement(): HTMLElement {
    return this.placeholder;
  }

  /** Every message element across both sections, in document order. */
  messageItems(): HTMLElement[] {
    return Array.from(this.list.querySelectorAll<HTMLElement>(`.${MESSAGE_CLASS}`));
  }

  /** Appends a new message to the Active section. */
  append(item: HTMLElement): void {
    this.placeholder.hidden = true;
    this.active.appendChild(item);
  }

  /**
   * Moves messages so the first `archivedCount` are in the Archived section and the rest are in
   * Active. Elements are moved, not copied, so their listeners and ids are kept.
   */
  setSplit(archivedCount: number): void {
    const items = this.messageItems();
    const count = Math.min(Math.max(0, archivedCount), items.length);
    items.forEach((item, index) => {
      const target = index < count ? this.archived : this.active;
      if (item.parentElement !== target) {
        target.appendChild(item);
      }
    });
    this.archived.hidden = count === 0;
  }

  /**
   * Sets the split for a loaded history: the FIFO estimate counts the newest messages that fit.
   * Call this once all history messages have been appended.
   */
  applyLoadSplit(messages: StoredMessage[], numCtx: number = DEFAULT_NUM_CTX): void {
    const active = activeCountForLoad(messages, numCtx);
    this.setSplit(messages.length - active);
  }

  /**
   * Sets the split from a live usage event. `historyMessages` is the number of prior messages sent
   * with the request. The newest of them, plus the current user message and the reply, are active.
   * Everything older is archived. `reply` is the assistant bubble the usage belongs to.
   */
  applyUsageSplit(reply: HTMLElement, historyMessages: number): void {
    const items = this.messageItems();
    const replyIndex = items.indexOf(reply);
    if (replyIndex < 0) {
      return;
    }
    // The user message is directly above the reply; the history sits above it.
    const activeStart = Math.max(0, replyIndex - 1 - historyMessages);
    this.setSplit(activeStart);
  }

  /** Removes every message and shows the placeholder again. Sections are kept. */
  clear(): void {
    for (const item of this.messageItems()) {
      item.remove();
    }
    this.archived.hidden = true;
    this.placeholder.hidden = false;
  }
}
