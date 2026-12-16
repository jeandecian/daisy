/**
 * Proposal extraction for finished replies. Finds daisy-proposal fences (python fences are a
 * fallback) and stages them in the artifacts panel for human review. Nothing is written here.
 */

declare global {
  interface Window {
    /** Set by artifacts.ts once the artifacts panel has loaded. */
    daisyArtifacts?: {
      stageProposal(files: Record<string, { before: string; after: string }>): Promise<string | null>;
      rejudge(proposalId: string): Promise<void>;
    };
  }
}

/**
 * Primary proposal fence: ```daisy-proposal path=<relative path>, then the body, then a closing
 * fence line. The path may be bare or wrapped in single or double quotes.
 */
const PROPOSAL_FENCE = /```daisy-proposal[ \t]+path=("[^"\n]+"|'[^'\n]+'|[^\s`]+)[ \t]*\r?\n([\s\S]*?)\r?\n```/g;

/** Fallback fence: a python block. Its target is found from a leading comment or nearby prose. */
const PYTHON_FENCE = /```(?:python|py)[ \t]*\r?\n([\s\S]*?)\r?\n```/g;

/** Leading comment that names the target file, e.g. `# file: extensions/x.py`. */
const PATH_COMMENT = /^\s*#\s*(?:file|path|filepath)\s*:\s*(\S+)/i;

/** A workspace path under extensions/ ending in .py, found in prose or in the first lines of code. */
const EXTENSION_PATH = /(?:^|[\s`'"(])(extensions\/[\w\-./]+\.py)\b/g;

/** How much text before a python block is searched for a target path. */
const PRECEDING_WINDOW_CHARS = 240;

/**
 * Accepts only workspace-relative paths. Absolute paths, backslashes and ".." segments are
 * rejected here as a first line of defence; the backend validates the paths again.
 */
function cleanPath(raw: string): string | null {
  let path = raw.trim();
  if (path.length >= 2 && (path[0] === '"' || path[0] === "'") && path[path.length - 1] === path[0]) {
    path = path.slice(1, -1).trim();
  }
  if (path === "" || path.startsWith("/") || path.indexOf("\\") !== -1) {
    return null;
  }
  for (const segment of path.split("/")) {
    if (segment === ".." || segment === "") {
      return null;
    }
  }
  return path;
}

/** Returns the last extensions/*.py path mentioned in `text`, or null. */
function lastExtensionPath(text: string): string | null {
  const pattern = new RegExp(EXTENSION_PATH.source, "g");
  let found: string | null = null;
  let match = pattern.exec(text);
  while (match) {
    found = match[1] ?? null;
    match = pattern.exec(text);
  }
  return found === null ? null : cleanPath(found);
}

/**
 * Works out the target path for a python block. Order: a leading path comment in the block,
 * then an extensions/*.py path in the first lines of the block, then one in the prose just before it.
 */
function pythonBlockTarget(body: string, preceding: string): string | null {
  const lines = body.split(/\r?\n/);
  const comment = PATH_COMMENT.exec(lines[0] ?? "");
  if (comment && comment[1]) {
    const fromComment = cleanPath(comment[1]);
    if (fromComment) {
      return fromComment;
    }
  }
  const fromHead = lastExtensionPath(lines.slice(0, 3).join("\n"));
  if (fromHead) {
    return fromHead;
  }
  return lastExtensionPath(preceding.slice(-PRECEDING_WINDOW_CHARS));
}

/**
 * Extracts file proposals from a finished reply. Returns a map of relative path to proposed content.
 * The primary `daisy-proposal` fence is read first. Python fences are a fallback and only count when
 * a target path can be identified. A path repeated in one reply keeps its last block.
 */
export function extractProposalBlocks(text: string): Record<string, string> {
  const files: Record<string, string> = {};

  const primary = new RegExp(PROPOSAL_FENCE.source, "g");
  let match = primary.exec(text);
  while (match) {
    const path = cleanPath(match[1] ?? "");
    if (path) {
      files[path] = match[2] ?? "";
    }
    match = primary.exec(text);
  }

  const python = new RegExp(PYTHON_FENCE.source, "g");
  match = python.exec(text);
  while (match) {
    const body = match[1] ?? "";
    const path = pythonBlockTarget(body, text.slice(0, match.index));
    if (path && files[path] === undefined) {
      files[path] = body;
    }
    match = python.exec(text);
  }

  return files;
}

/**
 * Stages the proposals in a finished reply for review in the artifacts panel. Each path and content
 * pair is staged once per turn (tracked in `stagedKeys`). Nothing is written here; the reviewer must
 * approve in the artifacts panel.
 */
export async function stageProposalsFromReply(text: string, stagedKeys: Set<string>): Promise<void> {
  const blocks = extractProposalBlocks(text);
  const fresh: Record<string, { before: string; after: string }> = {};
  let count = 0;
  for (const path of Object.keys(blocks)) {
    const after = blocks[path] ?? "";
    const key = `${path}\u0000${after}`;
    if (stagedKeys.has(key)) {
      continue;
    }
    stagedKeys.add(key);
    fresh[path] = { before: "", after };
    count++;
  }
  if (count === 0) {
    return;
  }
  const stage = window.daisyArtifacts?.stageProposal;
  if (!stage) {
    console.warn("Proposal blocks found but the artifacts panel is not loaded");
    return;
  }
  await stage(fresh);
}
