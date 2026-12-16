/**
 * Session sidebar: lists chat sessions, creates and deletes them, and switches the chat pane
 * between them. Every call goes to the sidecar's /sessions routes with the bearer token. Titles
 * are written with textContent, never innerHTML, because they come from user messages.
 */

export interface SessionSummary {
  id: number;
  title: string;
  created_at: string;
  updated_at: string;
}

interface SessionMessage {
  id: number;
  role: "user" | "assistant" | "system";
  content: string;
}

interface SidecarTarget {
  port: number;
  token: string;
}

/** Callbacks into main.ts, so this module never reads the chat state directly. */
export interface SessionHooks {
  getConnection: () => SidecarTarget | null;
  isBusy: () => boolean;
  clearChat: () => void;
  appendMessage: (msg: { role: "user" | "assistant"; text: string }) => void;
}

const HISTORY_LIMIT = 500;

function requireEl<T extends HTMLElement>(selector: string): T {
  const el = document.querySelector<T>(selector);
  if (!el) {
    throw new Error(`Missing required element: ${selector}`);
  }
  return el;
}

const listEl = requireEl<HTMLElement>("#session-list");
const emptyEl = requireEl<HTMLElement>("#session-empty");
const newButton = requireEl<HTMLButtonElement>("#session-new");

let hooks: SessionHooks | null = null;
let activeId: number | null = null;
let sessions: SessionSummary[] = [];
/** Bumped on every switch, create, or delete, so a slow history load cannot overwrite a newer choice. */
let switchToken = 0;

/** Sends an authenticated request to the sidecar and throws on any non-2xx status. */
async function send(path: string, init: RequestInit = {}): Promise<Response> {
  const target = hooks?.getConnection();
  if (!target) {
    throw new Error("Backend is not connected.");
  }
  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${target.token}`);
  if (init.body !== undefined) {
    headers.set("Content-Type", "application/json");
  }
  const response = await fetch(`http://127.0.0.1:${target.port}${path}`, {
    ...init,
    headers,
  });
  if (!response.ok) {
    throw new Error(`Request to ${path} failed with HTTP ${response.status}`);
  }
  return response;
}

async function api<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await send(path, init);
  return (await response.json()) as T;
}

function renderList(): void {
  listEl.replaceChildren();
  for (const session of sessions) {
    const item = document.createElement("li");
    item.className = "session-row";

    const button = document.createElement("button");
    button.type = "button";
    button.className = "session-item";
    button.dataset.sessionId = String(session.id);
    button.textContent = session.title;
    if (session.id === activeId) {
      button.setAttribute("aria-current", "true");
    }
    button.addEventListener("click", () => {
      void switchSession(session.id);
    });

    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "session-delete";
    remove.textContent = "×";
    remove.title = "Delete chat";
    remove.setAttribute("aria-label", `Delete chat: ${session.title}`);
    remove.addEventListener("click", (event: MouseEvent) => {
      // Keep the click from reaching any ancestor handler or form default action.
      event.preventDefault();
      event.stopPropagation();
      void removeSession(session.id);
    });

    item.append(button, remove);
    listEl.appendChild(item);
  }
  emptyEl.hidden = sessions.length > 0;
}

/** Reloads the session list from the sidecar and redraws the sidebar. */
export async function refreshSessions(): Promise<void> {
  if (!hooks) {
    return;
  }
  try {
    sessions = await api<SessionSummary[]>("/sessions");
    renderList();
  } catch (error) {
    console.warn("Could not load sessions", error);
  }
}

/** Makes `id` the active session and redraws the chat pane with its stored messages. */
export async function switchSession(id: number): Promise<void> {
  if (!hooks || hooks.isBusy() || id === activeId) {
    return;
  }
  const token = ++switchToken;
  try {
    const rows = await api<SessionMessage[]>(
      `/sessions/${id}/messages?limit=${HISTORY_LIMIT}`,
    );
    if (token !== switchToken || !hooks) {
      return;
    }
    activeId = id;
    hooks.clearChat();
    for (const row of rows) {
      if (row.role === "user" || row.role === "assistant") {
        hooks.appendMessage({ role: row.role, text: row.content });
      }
    }
    renderList();
  } catch (error) {
    console.warn("Could not open session", error);
  }
}

/** Creates a new empty session and switches the chat pane to it. */
async function createAndSwitch(): Promise<void> {
  if (!hooks || hooks.isBusy()) {
    return;
  }
  try {
    const created = await api<SessionSummary>("/sessions", {
      method: "POST",
      body: JSON.stringify({}),
    });
    switchToken++;
    activeId = created.id;
    hooks.clearChat();
    sessions = [created, ...sessions.filter((s) => s.id !== created.id)];
    renderList();
  } catch (error) {
    console.warn("Could not create session", error);
  }
}

/**
 * Deletes a session and its messages on the sidecar. The sidecar answers 204 with no body, so the
 * response is not parsed. Any network failure (including a refused CORS preflight) or non-2xx
 * status rejects, and the caller is responsible for reporting it.
 */
export async function deleteSession(id: number): Promise<void> {
  await send(`/sessions/${id}`, { method: "DELETE" });
}

/**
 * Deletes a session from the sidecar and the sidebar. If it was the active session, the chat pane
 * moves to the most recently updated remaining session, or to a new empty one when none remain.
 * A failed delete is logged with console.error and the list is re-synced from the sidecar.
 */
async function removeSession(id: number): Promise<void> {
  if (!hooks || hooks.isBusy()) {
    return;
  }
  try {
    await deleteSession(id);
  } catch (error) {
    console.error(`Could not delete session ${id}`, error);
    await refreshSessions();
    return;
  }
  const wasActive = id === activeId;
  sessions = sessions.filter((s) => s.id !== id);
  if (wasActive) {
    switchToken++;
    activeId = null;
    hooks.clearChat();
  }
  renderList();
  if (!wasActive) {
    return;
  }
  const next = sessions[0];
  if (next !== undefined) {
    await switchSession(next.id);
  } else {
    await createAndSwitch();
  }
}

/** The session that new messages go to. Creates one on first send when none is active. */
export async function ensureActiveSession(): Promise<number> {
  if (activeId !== null) {
    return activeId;
  }
  const created = await api<SessionSummary>("/sessions", {
    method: "POST",
    body: JSON.stringify({}),
  });
  activeId = created.id;
  sessions = [created, ...sessions];
  renderList();
  return created.id;
}

export function activeSessionId(): number | null {
  return activeId;
}

/** Wires the sidebar, then loads the list and opens the most recently updated session. */
export async function initSessions(next: SessionHooks): Promise<void> {
  hooks = next;
  newButton.addEventListener("click", () => {
    void createAndSwitch();
  });
  await refreshSessions();
  const first = sessions[0];
  if (first !== undefined) {
    await switchSession(first.id);
  }
}
