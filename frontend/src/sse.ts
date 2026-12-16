/**
 * Server-Sent Events parsing for the chat stream. Accepts CRLF, LF, or CR line endings, since
 * sse-starlette defaults to CRLF and a plain "\n\n" split never matches.
 */

/** SSE event boundary: a blank line, where a line ends in CRLF, LF, or CR. */
export const SSE_BOUNDARY = /\r\n\r\n|\n\n|\r\r/;

/** Parses one complete SSE block into its event name and data payload, or null when it has no data. */
export function parseSseBlock(block: string): { event: string; data: string } | null {
  let event = "message";
  const dataLines: string[] = [];
  for (const line of block.split(/\r\n|\n|\r/)) {
    if (line.startsWith("event:")) {
      event = line.slice("event:".length).trim();
    } else if (line.startsWith("data:")) {
      dataLines.push(line.slice("data:".length).replace(/^ /, ""));
    }
    // Lines starting with ":" are comments (keep-alive pings) and are ignored.
  }
  if (dataLines.length === 0) {
    return null;
  }
  return { event, data: dataLines.join("\n") };
}

/** Reads a string field from a JSON payload. Data that is not JSON is returned unchanged. */
export function readField(data: string, key: string): string {
  try {
    const parsed = JSON.parse(data) as Record<string, unknown>;
    const value = parsed[key];
    return typeof value === "string" ? value : "";
  } catch {
    return data;
  }
}
