/**
 * Optional $0 Cloudflare Worker webhook for bidirectional Telegram -> GitHub Actions dispatch.
 *
 * Required Worker Secrets / Environment Variables:
 *   - TELEGRAM_BOT_TOKEN       : Telegram Bot token
 *   - TELEGRAM_CHAT_ID         : Authorized operator chat ID (strict allowlist)
 *   - TELEGRAM_WEBHOOK_SECRET  : Optional X-Telegram-Bot-Api-Secret-Token validation secret
 *   - GITHUB_PAT               : Fine-grained or classic PAT with `actions:write` on dnr-ds-forge
 *   - GITHUB_REPO              : Target repo (default: "surzua/dnr-ds-forge")
 *   - WORKFLOW_FILE            : Workflow filename (default: "weekly_ds_forge.yml")
 */

const ALLOWED_COMMANDS = new Set([
  "status",
  "approve",
  "revise",
  "iterate",
  "skip",
  "key",
  "discard",
  "help",
]);

function escapeHtml(text) {
  return String(text || "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;");
}

async function sendTelegramMessage(env, textHtml) {
  const url = `https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/sendMessage`;
  await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      chat_id: String(env.TELEGRAM_CHAT_ID),
      text: textHtml,
      parse_mode: "HTML",
    }),
  });
}

async function dispatchGitHubWorkflow(env, inputs) {
  const repo = env.GITHUB_REPO || "surzua/dnr-ds-forge";
  const workflowFile = env.WORKFLOW_FILE || "weekly_ds_forge.yml";
  const url = `https://api.github.com/repos/${repo}/actions/workflows/${workflowFile}/dispatches`;
  const resp = await fetch(url, {
    method: "POST",
    headers: {
      Authorization: `Bearer ${env.GITHUB_PAT}`,
      Accept: "application/vnd.github+json",
      "X-GitHub-Api-Version": "2022-11-28",
      "User-Agent": "dnr-ds-forge-telegram-worker/1.0",
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      ref: "main",
      inputs,
    }),
  });
  if (!resp.ok) {
    const errText = (await resp.text()).slice(0, 300);
    throw new Error(`GitHub dispatch failed (HTTP ${resp.status}): ${errText}`);
  }
}

export default {
  async fetch(request, env) {
    if (request.method !== "POST") {
      return new Response("dnr-ds-forge telegram worker ok", { status: 200 });
    }

    if (env.TELEGRAM_WEBHOOK_SECRET) {
      const incomingSecret = request.headers.get("X-Telegram-Bot-Api-Secret-Token") || "";
      if (incomingSecret !== env.TELEGRAM_WEBHOOK_SECRET) {
        return new Response("Unauthorized", { status: 401 });
      }
    }

    let update;
    try {
      update = await request.json();
    } catch {
      return new Response("Bad Request", { status: 400 });
    }

    const message = update.message || update.edited_message;
    if (!message || !message.chat) {
      return new Response("OK", { status: 200 });
    }

    // Strict chat ID allowlist: silently ignore unauthorized chats
    if (String(message.chat.id) !== String(env.TELEGRAM_CHAT_ID)) {
      return new Response("OK", { status: 200 });
    }

    const text = String(message.text || "").trim();
    if (!text.startsWith("/")) {
      return new Response("OK", { status: 200 });
    }

    const [head, ...restTokens] = text.split(/\s+/);
    const cmd = head.slice(1).split("@")[0].toLowerCase();
    const rest = restTokens.join(" ").trim();

    if (!ALLOWED_COMMANDS.has(cmd)) {
      return new Response("OK", { status: 200 });
    }

    if (cmd === "help") {
      await sendTelegramMessage(
        env,
        "🤖 <b>dnr-ds-forge</b>\nComandos: <code>/status</code>, <code>/approve</code>, <code>/iterate &lt;instrucción&gt;</code>, <code>/revise &lt;instrucción&gt;</code>, <code>/skip</code>, <code>/key NOMBRE=VALOR</code>, <code>/discard</code>."
      );
      return new Response("OK", { status: 200 });
    }

    // Dispatch direct workflow_dispatch inputs instead of `poll_telegram` (calling `getUpdates`
    // while a Telegram webhook is active causes HTTP 409 Conflict and drops the consumed message).
    if (cmd === "key") {
      await sendTelegramMessage(
        env,
        "🔐 Por seguridad, <code>/key NOMBRE=VALOR</code> no se envía por GitHub Actions inputs. Ejecútalo localmente con <code>ds-forge poll-telegram --once</code> o el LaunchAgent."
      );
      return new Response("OK", { status: 200 });
    }

    const inputs = { action: cmd };
    const firstToken = rest.split(/\s+/)[0] || "";
    if (firstToken.startsWith("run_")) {
      inputs.run_id = firstToken;
      if (cmd === "revise" || cmd === "iterate") {
        inputs.revise_instruction = rest.slice(firstToken.length).trim();
      }
    } else if (cmd === "revise" || cmd === "iterate") {
      inputs.revise_instruction = rest;
    }

    try {
      await dispatchGitHubWorkflow(env, inputs);
      await sendTelegramMessage(
        env,
        `⏳ Comando <code>/${escapeHtml(cmd)}</code> recibido. Ejecutando flujo <code>${escapeHtml(inputs.action)}</code> en GitHub Actions…`
      );
    } catch (err) {
      await sendTelegramMessage(
        env,
        `🚨 Error despachando <code>/${escapeHtml(cmd)}</code>: <code>${escapeHtml(err.message)}</code>`
      );
    }

    return new Response("OK", { status: 200 });
  },
};
