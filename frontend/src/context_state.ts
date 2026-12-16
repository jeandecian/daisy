/**
 * Shared out-of-context check. A chat message is out of context when ChatWindow has moved it into
 * the Archived section (the .chat-section--archived element). The chat and the prompt library both
 * use this so their stale styling follows the same rule.
 */

export const ARCHIVED_SECTION_SELECTOR = ".chat-section--archived";

/** True when the message element sits in the Archived section, so it is outside the model's context. */
export function isOutOfContext(item: Element): boolean {
  return item.closest(ARCHIVED_SECTION_SELECTOR) !== null;
}
