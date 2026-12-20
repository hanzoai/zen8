/**
 * Zen 8 Public Example: OpenAI-Compatible Streaming & Unlimited QSA Sliding Window
 *
 * Demonstrates calling either:
 *   1. Hanzo Cloud (`https://api.hanzo.ai/v1/chat/completions`), or
 *   2. Local `hanzo-engine` started with Unlimited QSA sliding-window flags:
 *        hanzo-engine serve -m zenlm/zen7-35b-a3b --port 36900 \
 *          --qsa-unlimited-window --qsa-window-tokens 16384
 *
 * NOTE: Full Zen 8 weights and training pipelines are a Private Research Preview
 * exclusively for Selected Researchers, Alpha Testers, and Design Partners.
 *   - Research Access: https://hanzo.ai/research-access
 *   - Beta & Hardware Partner Signup: https://hanzo.ai/beta/research
 *   - Open-Weight Zen 7 & Hanzo Engine: https://hanzo.ai | https://docs.hanzo.ai
 *
 * Usage:
 *   npx tsx examples/api_chat_and_unlimited_qsa.ts --dry-run
 *   HANZO_API_KEY=... npx tsx examples/api_chat_and_unlimited_qsa.ts
 *   HANZO_BASE_URL=http://127.0.0.1:36900/v1 npx tsx examples/api_chat_and_unlimited_qsa.ts
 */

export interface ChatMessage {
  role: "system" | "user" | "assistant";
  content: string;
}

export interface QsaRuntimeOptions {
  /** Enables constant-memory recurrent state + bounded sliding-window attention. */
  unlimitedWindow: boolean;
  /** Active sliding-window token budget for local QSA attention layers. */
  windowTokens: number;
  /** Optional KV/window quantization mode supported by hanzo-engine. */
  kvQuantization: "fp16" | "q8_0" | "q4_0";
}

export interface ChatCompletionRequest {
  model: string;
  messages: ChatMessage[];
  stream: boolean;
  temperature?: number;
  max_tokens?: number;
  extra_body?: {
    qsa?: {
      unlimited_window: boolean;
      window_tokens: number;
      kv_quantization: string;
    };
  };
}

interface StreamDeltaChunk {
  choices?: Array<{
    delta?: {
      content?: string;
    };
    finish_reason?: string | null;
  }>;
}

const DEFAULT_BASE_URL = "https://api.hanzo.ai/v1";
const OPEN_WEIGHT_DEFAULT_MODEL = "zen7-35b-a3b";
const ZEN8_PREVIEW_MODEL = "zen8-research-preview";

export function buildLocalEngineCliArgs(
  model: string,
  port: number,
  qsa: QsaRuntimeOptions,
): string[] {
  const args = [
    "hanzo-engine",
    "serve",
    "--model",
    model,
    "--port",
    String(port),
    "--qsa-window-tokens",
    String(qsa.windowTokens),
    "--kv-quant",
    qsa.kvQuantization,
  ];
  if (qsa.unlimitedWindow) {
    args.push("--qsa-unlimited-window");
  }
  return args;
}

export function buildRequestHeaders(
  apiKey: string | undefined,
  zen8PreviewToken: string | undefined,
  qsa: QsaRuntimeOptions,
): Record<string, string> {
  const headers: Record<string, string> = {
    "Content-Type": "application/json",
    "X-Hanzo-QSA-Unlimited-Window": String(qsa.unlimitedWindow),
    "X-Hanzo-QSA-Window-Tokens": String(qsa.windowTokens),
    "X-Hanzo-QSA-KV-Quant": qsa.kvQuantization,
  };

  if (apiKey) {
    headers["Authorization"] = `Bearer ${apiKey}`;
  }
  if (zen8PreviewToken) {
    headers["X-Hanzo-Research-Preview-Token"] = zen8PreviewToken;
  }
  return headers;
}

export async function streamChatCompletion(
  baseUrl: string,
  headers: Record<string, string>,
  payload: ChatCompletionRequest,
): Promise<string> {
  const endpoint = `${baseUrl.replace(/\/+$/, "")}/chat/completions`;
  const response = await fetch(endpoint, {
    method: "POST",
    headers,
    body: JSON.stringify(payload),
  });

  if (!response.ok) {
    const errorText = await response.text();
    throw new Error(`HTTP ${response.status} from ${endpoint}: ${errorText}`);
  }

  if (!response.body) {
    throw new Error("Response stream body was empty.");
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder("utf-8");
  let buffer = "";
  let assembled = "";

  while (true) {
    const { done, value } = await reader.read();
    if (done) {
      break;
    }

    buffer += decoder.decode(value, { stream: true });
    const lines = buffer.split("\n");
    buffer = lines.pop() ?? "";

    for (const rawLine of lines) {
      const line = rawLine.trim();
      if (!line.startsWith("data:")) {
        continue;
      }
      const data = line.slice("data:".length).trim();
      if (data === "[DONE]") {
        return assembled;
      }

      const chunk = JSON.parse(data) as StreamDeltaChunk;
      const delta = chunk.choices?.[0]?.delta?.content;
      if (delta) {
        assembled += delta;
        process.stdout.write(delta);
      }
    }
  }

  return assembled;
}

async function main(): Promise<void> {
  const dryRun = process.argv.includes("--dry-run");
  const baseUrl = process.env.HANZO_BASE_URL ?? DEFAULT_BASE_URL;
  const apiKey = process.env.HANZO_API_KEY;
  const zen8PreviewToken = process.env.ZEN8_PREVIEW_TOKEN;

  const model =
    process.env.HANZO_MODEL ??
    (zen8PreviewToken ? ZEN8_PREVIEW_MODEL : OPEN_WEIGHT_DEFAULT_MODEL);

  const qsa: QsaRuntimeOptions = {
    unlimitedWindow: true,
    windowTokens: 16384,
    kvQuantization: "q8_0",
  };

  const payload: ChatCompletionRequest = {
    model,
    stream: true,
    temperature: 0.2,
    max_tokens: 256,
    messages: [
      {
        role: "system",
        content:
          "You are a concise systems assistant explaining hybrid linear-recurrent and sliding-window inference.",
      },
      {
        role: "user",
        content:
          "Explain how a bounded sliding-window attention buffer pairs with linear recurrent state for long sessions.",
      },
    ],
    extra_body: {
      qsa: {
        unlimited_window: qsa.unlimitedWindow,
        window_tokens: qsa.windowTokens,
        kv_quantization: qsa.kvQuantization,
      },
    },
  };

  const headers = buildRequestHeaders(apiKey, zen8PreviewToken, qsa);

  if (dryRun) {
    const cli = buildLocalEngineCliArgs("zenlm/zen7-35b-a3b", 36900, qsa);
    console.log("=== Dry Run: Zen 8 / Hanzo Engine Unlimited QSA Request ===");
    console.log("Local CLI equivalent:", cli.join(" "));
    console.log("Endpoint:", `${baseUrl.replace(/\/+$/, "")}/chat/completions`);
    console.log(
      "Headers:",
      JSON.stringify(
        {
          ...headers,
          ...(headers["Authorization"] ? { Authorization: "Bearer <redacted>" } : {}),
          ...(headers["X-Hanzo-Research-Preview-Token"]
            ? { "X-Hanzo-Research-Preview-Token": "<redacted>" }
            : {}),
        },
        null,
        2,
      ),
    );
    console.log("Payload:", JSON.stringify(payload, null, 2));
    if (!zen8PreviewToken) {
      console.log(
        "\nNote: ZEN8_PREVIEW_TOKEN is not set; defaulting to open-weight Zen 7.",
      );
      console.log("Apply for Zen 8 Research Access: https://hanzo.ai/research-access");
      console.log("Submit Hardware Profile:         https://hanzo.ai/beta/research");
    }
    return;
  }

  const isLocal =
    baseUrl.startsWith("http://127.0.0.1") || baseUrl.startsWith("http://localhost");
  if (!isLocal && !apiKey) {
    console.error(
      "Missing HANZO_API_KEY for Hanzo Cloud. Pass --dry-run, set HANZO_API_KEY, or point HANZO_BASE_URL to local hanzo-engine.",
    );
    process.exit(1);
  }

  await streamChatCompletion(baseUrl, headers, payload);
  process.stdout.write("\n");
}

main().catch((err: unknown) => {
  console.error("Request failed:", err instanceof Error ? err.message : String(err));
  process.exit(1);
});
