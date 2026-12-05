// Parse the credential fields marimo publishes in its Pair prompt.
export function readPairPrompt(text) {
  const url = text.match(
    /^\s*(?:URL|Connect to the notebook at):\s*(https?:\/\/[^\s"'\x60<>]+)/im,
  )?.[1];
  if (!url)
    throw Error("Copy the full prompt from Pair with an agent → Prompt.");
  const token =
    text.match(
      /(?:\bMARIMO_TOKEN=|--token\s+)['"]?([A-Za-z0-9_./+=:~-]+)/,
    )?.[1] || "";
  const notebook = text.match(/^Notebook:\s*(\S+)/im)?.[1] || "";
  const session = text.match(/^Session:\s*(\S+)/im)?.[1] || "";
  return { url, token, notebook, session };
}
