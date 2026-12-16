/**
 * Token usage for one assistant turn. Parses the `usage` SSE event, renders a compact metrics line
 * plus a context window meter after the reply, and draws a boundary above the messages the model
 * can no longer see.
 */

/** Wire shape of the `usage` event payload, as sent by the backend (snake_case). */
export interface UsageData {
  prompt_tokens: number;
  completion_tokens: number;
  total_tokens: number;
  eval_duration_ms: number | null;
  context_window_size: number;
  context_usage_percent: number;
  history_messages: number;
}

export type ContextLevel = "low" | "medium" | "high";

const USAGE_BADGE_CLASS = "usage-badge";
const MESSAGE_CLASS = "chat-message";
const BOUNDARY_CLASS = "context-boundary";
const OUT_OF_CONTEXT_CLASS = "out-of-context";
const BOUNDARY_LABEL = "Active context boundary";
const MEDIUM_PERCENT = 75;
const HIGH_PERCENT = 90;
const MS_PER_SECOND = 1000;
const TOKENS_PER_SECOND_DECIMALS = 1;

function isCount(value: unknown): value is number {
  return typeof value === "number" && Number.isFinite(value) && value >= 0;
}

/** Parses a `usage` event payload. Returns null when a required field is missing or invalid. */
export function parseUsageData(data: string): UsageData | null {
  let raw: unknown;
  try {
    raw = JSON.parse(data);
  } catch {
    return null;
  }
  if (typeof raw !== "object" || raw === null) {
    return null;
  }
  const fields = raw as Record<string, unknown>;
  if (
    !isCount(fields.prompt_tokens) ||
    !isCount(fields.completion_tokens) ||
    !isCount(fields.total_tokens) ||
    !isCount(fields.context_window_size) ||
    !isCount(fields.context_usage_percent)
  ) {
    return null;
  }
  const evalDuration = fields.eval_duration_ms;
  return {
    prompt_tokens: fields.prompt_tokens,
    completion_tokens: fields.completion_tokens,
    total_tokens: fields.total_tokens,
    eval_duration_ms: isCount(evalDuration) ? evalDuration : null,
    context_window_size: fields.context_window_size,
    context_usage_percent: fields.context_usage_percent,
    history_messages: isCount(fields.history_messages) ? fields.history_messages : 0,
  };
}

/** Generation speed from completion tokens and the eval duration, or null when not measurable. */
export function tokensPerSecond(usage: UsageData): number | null {
  const ms = usage.eval_duration_ms;
  if (ms === null || ms <= 0 || usage.completion_tokens === 0) {
    return null;
  }
  return usage.completion_tokens / (ms / MS_PER_SECOND);
}

/** Maps a context percentage to the meter level that drives its colour. */
export function contextLevel(percent: number): ContextLevel {
  if (percent >= HIGH_PERCENT) {
    return "high";
  }
  if (percent >= MEDIUM_PERCENT) {
    return "medium";
  }
  return "low";
}

function clampPercent(percent: number): number {
  return Math.min(100, Math.max(0, percent));
}

/** Builds the metrics line, e.g. "12 in · 30 out · 15.0 tok/s". */
export function metricsText(usage: UsageData): string {
  const parts = [
    `${usage.prompt_tokens.toLocaleString("en-US")} in`,
    `${usage.completion_tokens.toLocaleString("en-US")} out`,
  ];
  const speed = tokensPerSecond(usage);
  if (speed !== null) {
    parts.push(`${speed.toFixed(TOKENS_PER_SECOND_DECIMALS)} tok/s`);
  }
  return parts.join(" · ");
}

/** Builds the badge: metrics, a context meter, and the context percentage with the window size. */
export function renderUsageBadge(usage: UsageData): HTMLElement {
  const percent = clampPercent(usage.context_usage_percent);
  const badge = document.createElement("div");
  badge.className = USAGE_BADGE_CLASS;

  const metrics = document.createElement("span");
  metrics.className = "usage-metrics";
  metrics.textContent = metricsText(usage);

  const meter = document.createElement("div");
  meter.className = "usage-meter";
  meter.dataset.level = contextLevel(percent);
  meter.setAttribute("role", "meter");
  meter.setAttribute("aria-label", "Context window used");
  meter.setAttribute("aria-valuemin", "0");
  meter.setAttribute("aria-valuemax", "100");
  meter.setAttribute("aria-valuenow", String(Math.round(percent)));
  const fill = document.createElement("span");
  fill.className = "usage-meter-fill";
  fill.style.width = `${percent}%`;
  meter.appendChild(fill);

  const context = document.createElement("span");
  context.className = "usage-context";
  context.textContent = `${percent.toFixed(1)}% of ${usage.context_window_size.toLocaleString("en-US")} context`;

  badge.append(metrics, meter, context);
  return badge;
}

/** Removes any boundary divider and out-of-context dimming previously drawn in `list`. */
function clearContextBoundary(list: HTMLElement): void {
  for (const divider of Array.from(list.querySelectorAll(`.${BOUNDARY_CLASS}`))) {
    divider.remove();
  }
  for (const item of Array.from(list.querySelectorAll(`.${OUT_OF_CONTEXT_CLASS}`))) {
    item.classList.remove(OUT_OF_CONTEXT_CLASS);
  }
}

/**
 * Marks the messages the model cannot see and draws a divider above the first message it can.
 * The reply in `bubble` was generated from the current user message plus `historyMessages` prior
 * messages, so those are the messages in context. Everything older is dimmed and separated.
 */
export function applyContextBoundary(bubble: HTMLElement, historyMessages: number): void {
  const list = bubble.parentElement;
  if (!list) {
    return;
  }
  clearContextBoundary(list);
  const items = Array.from(list.querySelectorAll<HTMLElement>(`.${MESSAGE_CLASS}`));
  const replyIndex = items.indexOf(bubble);
  // The current user message sits directly above the reply.
  const userIndex = replyIndex - 1;
  const firstInContext = userIndex - historyMessages;
  if (userIndex < 0 || firstInContext <= 0) {
    return;
  }
  const anchor = items[firstInContext];
  if (!anchor) {
    return;
  }
  for (const item of items.slice(0, firstInContext)) {
    item.classList.add(OUT_OF_CONTEXT_CLASS);
  }
  const divider = document.createElement("div");
  divider.className = BOUNDARY_CLASS;
  divider.setAttribute("role", "separator");
  const label = document.createElement("span");
  label.textContent = BOUNDARY_LABEL;
  divider.appendChild(label);
  anchor.before(divider);
}

/**
 * Handles a `usage` SSE event for the reply in `bubble`: renders the badge after the bubble,
 * replacing any badge already shown for it, then redraws the context boundary. Invalid payloads
 * are ignored.
 */
export function attachUsage(bubble: HTMLElement, data: string): void {
  const usage = parseUsageData(data);
  if (usage === null) {
    return;
  }
  const existing = bubble.nextElementSibling;
  if (existing instanceof HTMLElement && existing.classList.contains(USAGE_BADGE_CLASS)) {
    existing.remove();
  }
  bubble.after(renderUsageBadge(usage));
  applyContextBoundary(bubble, usage.history_messages);
}
