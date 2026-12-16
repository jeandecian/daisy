/**
 * Layout hooks for the split-pane view: the prompt library inside the left sidebar, and the chat
 * list in the centre pane. Throws when a required element is missing, so a markup change fails loudly.
 */

export interface LayoutElements {
  promptList: HTMLElement;
  chatList: HTMLElement;
  chatPlaceholder: HTMLElement;
}

function requireEl<T extends HTMLElement>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Missing required element: ${selector}`);
  }
  return el;
}

/** Resolves the elements the split-pane layout needs. */
export function layoutElements(): LayoutElements {
  return {
    promptList: requireEl<HTMLElement>("#prompt-library"),
    chatList: requireEl<HTMLElement>("#chat-messages"),
    chatPlaceholder: requireEl<HTMLElement>("#chat-placeholder"),
  };
}
