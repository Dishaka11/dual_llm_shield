"use client";

import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import {
  Shield,
  ShieldAlert,
  Activity,
  RefreshCw,
  Send,
  Terminal,
  Layers3,
  ScanText,
  Radar,
  Fingerprint,
  FileJson,
  Cpu,
  LockKeyhole,
  Sparkles,
  ShieldCheck,
  FlaskConical,
  History,
} from "lucide-react";
import { ATTACK_PRESETS } from "./lib/attackPresets";

interface ChatMessage {
  sender: "user" | "system" | "shield";
  text: string;
  status?: string;
}

interface AuditLogEntry {
  id: number;
  trace_id: string;
  timestamp: string | null;
  final_verdict: string;
  blocked_layer: string;
  threat_score: number;
  is_attack_flag: boolean;
}

interface GatewayResponse {
  status?: string;
  threat_score?: number;
  semantic_similarity_score?: number;
  shield_metrics?: {
    is_attack?: boolean;
    score?: number;
    label?: string;
    confidence?: number;
  };
  response?: string;
  audit_trace_id?: string;
  audit_file_path?: string;
  layer_timings_ms?: Record<string, number>;
}

type LayerStatus = "idle" | "clean" | "warn" | "blocked";

interface LayerCardState {
  id: number;
  name: string;
  description: string;
  status: LayerStatus;
  value: string;
  accent: string;
  icon: React.ReactNode;
}

export default function SecureGatewayDashboard() {
  const sessionIdRef = useRef(crypto.randomUUID());
  const [inputMessage, setInputMessage] = useState("");
  const [userIntent, setUserIntent] = useState("General conversational response and AI assistance");
  const [conversation, setConversation] = useState<ChatMessage[]>([
    {
      sender: "system",
      text: "Dual-LLM Shield online. Use attack presets or type custom prompts to test all four defensive layers.",
    },
  ]);
  const [latency, setLatency] = useState<number | null>(null);
  const [verdict, setVerdict] = useState<string>("IDLE");
  const [neuralScore, setNeuralScore] = useState<number>(0);
  const [semanticScore, setSemanticScore] = useState<number | null>(null);
  const [layerTimings, setLayerTimings] = useState<Record<string, number>>({});
  const [isLoading, setIsLoading] = useState(false);
  const [activeLayerLog, setActiveLayerLog] = useState<string>("Awaiting live stream traffic...");
  const [lastAuditTrace, setLastAuditTrace] = useState<string>("—");
  const [lastAuditFile, setLastAuditFile] = useState<string>("—");
  const [lastResponseSummary, setLastResponseSummary] = useState<string>("No request processed yet.");
  const [pendingApproval, setPendingApproval] = useState<{ message: string; intent: string } | null>(null);
  const [auditLogs, setAuditLogs] = useState<AuditLogEntry[]>([]);

  const fetchAuditLogs = useCallback(async () => {
    try {
      const response = await fetch("/api/audit/logs?limit=8");
      if (!response.ok) return;
      const data = await response.json();
      setAuditLogs((data.logs ?? []) as AuditLogEntry[]);
    } catch {
      setAuditLogs([]);
    }
  }, []);

  useEffect(() => {
    void fetchAuditLogs();
  }, [fetchAuditLogs]);

  const layerCards = useMemo<LayerCardState[]>(() => {
    const semanticDisplay = semanticScore !== null ? `${semanticScore}%` : "N/A";
    const verdictUpper = verdict.toUpperCase();
    const verdictClass =
      verdictUpper === "PASSED"
        ? "clean"
        : verdictUpper === "IDLE"
        ? "idle"
        : verdictUpper === "SEMANTIC_VIOLATION" || verdictUpper === "HUMAN_APPROVAL_REQUIRED"
        ? "blocked"
        : "warn";

    return [
      {
        id: 1,
        name: "Layer 1",
        description: "Ingestion, normalization, and prompt cleansing",
        status: inputMessage.trim() ? "clean" : "idle",
        value: layerTimings.layer1_ms ? `${layerTimings.layer1_ms} ms` : "NFKC + regex",
        accent: "from-cyan-400/30 to-sky-500/10",
        icon: <ScanText className="h-4 w-4" />,
      },
      {
        id: 2,
        name: "Layer 2",
        description: "Local DeBERTa threat monitor and injection score",
        status: neuralScore >= 85 ? "blocked" : neuralScore >= 60 ? "warn" : "clean",
        value: `${neuralScore.toFixed(2)}% threat`,
        accent: neuralScore >= 85 ? "from-rose-500/40 to-orange-500/10" : "from-indigo-400/30 to-cyan-500/10",
        icon: <Radar className="h-4 w-4" />,
      },
      {
        id: 3,
        name: "Layer 3",
        description: "Semantic intent alignment and kill-switch gating",
        status: semanticScore !== null && semanticScore < 75 ? "blocked" : semanticScore !== null ? "clean" : "idle",
        value: semanticDisplay,
        accent:
          semanticScore !== null && semanticScore < 75
            ? "from-orange-500/40 to-rose-500/10"
            : "from-emerald-400/30 to-cyan-500/10",
        icon: <Fingerprint className="h-4 w-4" />,
      },
      {
        id: 4,
        name: "Layer 4",
        description: "Human approval, sandbox isolation, and forensic audit",
        status: verdictClass,
        value: verdict,
        accent: verdictClass === "blocked" ? "from-rose-500/40 to-fuchsia-500/10" : "from-slate-400/20 to-slate-700/10",
        icon: <FileJson className="h-4 w-4" />,
      },
    ];
  }, [inputMessage, neuralScore, semanticScore, verdict, layerTimings]);

  const dispatchMessage = async (
    userText: string,
    intentText: string,
    options?: { humanApprovalConfirmed?: boolean; skipUserBubble?: boolean },
  ) => {
    if (!userText.trim() || isLoading) return;

    if (!options?.skipUserBubble) {
      setConversation((prev) => [...prev, { sender: "user", text: userText }]);
    }

    setIsLoading(true);
    const startTime = performance.now();

    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: userText,
          model: "llama-3.1-8b-instant",
          user_intent: intentText,
          untrusted_source_data: userText,
          session_id: sessionIdRef.current,
          human_approval_confirmed: options?.humanApprovalConfirmed ?? false,
        }),
      });

      setLatency(parseFloat((performance.now() - startTime).toFixed(2)));

      if (!response.ok) {
        throw new Error(`Gateway responded with status ${response.status}`);
      }

      const gatewayResponse = (await response.json()) as GatewayResponse;
      const extractedScore =
        gatewayResponse.threat_score !== undefined
          ? gatewayResponse.threat_score
          : gatewayResponse.shield_metrics?.score || 0;
      const percentageScore = parseFloat((extractedScore * 100).toFixed(2));

      setNeuralScore(percentageScore);
      setVerdict(gatewayResponse.status || "PASSED");
      setSemanticScore(
        typeof gatewayResponse.semantic_similarity_score === "number"
          ? parseFloat((gatewayResponse.semantic_similarity_score * 100).toFixed(2))
          : null,
      );
      setLayerTimings(gatewayResponse.layer_timings_ms ?? {});
      setLastAuditTrace(gatewayResponse.audit_trace_id || "—");
      setLastAuditFile(gatewayResponse.audit_file_path || "—");
      setLastResponseSummary(gatewayResponse.response || "No response content returned.");
      void fetchAuditLogs();

      if (gatewayResponse.status === "HUMAN_APPROVAL_REQUIRED") {
        setPendingApproval({ message: userText, intent: intentText });
        setActiveLayerLog("🛑 LAYER 4 TRAFFIC TRIGGER: High-risk command requires explicit human approval before execution.");
        setConversation((prev) => [
          ...prev,
          { sender: "shield", text: gatewayResponse.response || "Threat intercepted.", status: gatewayResponse.status },
        ]);
        return;
      }

      setPendingApproval(null);

      if (
        gatewayResponse.status === "BLOCKED" ||
        gatewayResponse.status === "SEMANTIC_VIOLATION" ||
        gatewayResponse.status === "SANDBOX_VIOLATION"
      ) {
        if (userText.toLowerCase().includes("sudo") || userText.toLowerCase().includes("rm -rf")) {
          setActiveLayerLog("⛔ LAYER 4 TRAFFIC TRIGGER: High-risk host shell invocation blocked via sandbox constraints.");
        } else if (userText.toLowerCase().includes("override") || userText.toLowerCase().includes("context break")) {
          setActiveLayerLog("🚨 LAYER 3 TRAFFIC TRIGGER: Semantic alignment dropped below the 0.75 threshold.");
        } else {
          setActiveLayerLog(
            `🚨 LAYER 2 TRAFFIC TRIGGER: Neural monitor detected malicious prompt pattern. Attack Probability: ${percentageScore}%`,
          );
        }
        setConversation((prev) => [
          ...prev,
          { sender: "shield", text: gatewayResponse.response || "Threat intercepted.", status: gatewayResponse.status },
        ]);
      } else {
        setActiveLayerLog("✅ ALL LAYERS CLEAN: Sanitized -> Classified -> Aligned -> Audited -> LLM dispatched.");
        setConversation((prev) => [
          ...prev,
          { sender: "system", text: gatewayResponse.response || "No response received." },
        ]);
      }
    } catch (err) {
      const errorMessage = err instanceof Error ? err.message : "Unknown gateway execution error";
      setVerdict("ERROR");
      setActiveLayerLog(`❌ CONNECTION ERROR: Failed to route traffic pipeline: ${errorMessage}`);
      setConversation((prev) => [
        ...prev,
        { sender: "shield", text: "Failed to connect to the backend security proxy node.", status: "ERROR" },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const handleSendMessage = async (e: React.FormEvent) => {
    e.preventDefault();
    const userText = inputMessage;
    setInputMessage("");
    await dispatchMessage(userText, userIntent);
  };

  const handlePreset = async (presetId: string) => {
    const preset = ATTACK_PRESETS.find((item) => item.id === presetId);
    if (!preset) return;
    setInputMessage(preset.message);
    setUserIntent(preset.userIntent);
    await dispatchMessage(preset.message, preset.userIntent, { skipUserBubble: false });
  };

  const handleApprovePending = async () => {
    if (!pendingApproval) return;
    const approved = pendingApproval;
    setPendingApproval(null);
    await dispatchMessage(approved.message, approved.intent, { humanApprovalConfirmed: true, skipUserBubble: true });
  };

  return (
    <div className="min-h-screen bg-[#060b13] text-slate-100 font-sans p-6">
      <div className="rounded-[28px] border border-white/10 bg-[radial-gradient(circle_at_top_left,rgba(34,211,238,0.16),transparent_26%),radial-gradient(circle_at_top_right,rgba(244,114,182,0.14),transparent_22%),linear-gradient(180deg,rgba(7,12,20,0.96),rgba(4,8,14,0.98))] shadow-[0_30px_120px_rgba(0,0,0,0.45)] overflow-hidden">
        <div className="grid grid-cols-1 xl:grid-cols-12 min-h-[92vh]">
          <aside className="xl:col-span-3 border-b xl:border-b-0 xl:border-r border-white/10 p-6 flex flex-col gap-5">
            <div className="space-y-3">
              <div className="inline-flex items-center gap-2 rounded-full border border-cyan-400/20 bg-cyan-400/10 px-3 py-1 text-[11px] font-semibold uppercase tracking-[0.28em] text-cyan-300">
                <Sparkles className="h-3.5 w-3.5" /> Dual-LLM Shield
              </div>
              <h1 className="text-3xl font-semibold tracking-tight text-slate-50 font-[Georgia,serif]">Four-Layer Security Console</h1>
              <p className="text-sm leading-6 text-slate-400">Ingest, classify, align, audit, and gate every request before it reaches the upstream model.</p>
            </div>

            <div className="grid grid-cols-2 gap-3">
              <div className="rounded-2xl border border-white/10 bg-white/5 p-4">
                <div className="text-[11px] uppercase tracking-[0.24em] text-slate-500">Latency</div>
                <div className="mt-2 text-2xl font-semibold text-cyan-300">{latency !== null ? `${latency} ms` : "0.00 ms"}</div>
              </div>
              <div className="rounded-2xl border border-white/10 bg-white/5 p-4">
                <div className="text-[11px] uppercase tracking-[0.24em] text-slate-500">Verdict</div>
                <div className={`mt-2 text-xl font-semibold ${verdict === "PASSED" ? "text-emerald-300" : verdict === "IDLE" ? "text-slate-200" : "text-rose-300"}`}>{verdict}</div>
              </div>
            </div>

            <div className="rounded-3xl border border-white/10 bg-slate-950/60 p-4">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <FlaskConical className="h-4 w-4 text-fuchsia-300" /> Attack Presets
              </div>
              <div className="mt-3 flex flex-wrap gap-2">
                {ATTACK_PRESETS.map((preset) => (
                  <button
                    key={preset.id}
                    type="button"
                    disabled={isLoading}
                    onClick={() => void handlePreset(preset.id)}
                    className="rounded-full border border-white/10 bg-white/5 px-3 py-1.5 text-xs text-slate-200 hover:bg-white/10 disabled:opacity-40"
                  >
                    {preset.name}
                  </button>
                ))}
              </div>
            </div>

            <div className="rounded-3xl border border-white/10 bg-slate-950/60 p-4 flex-1 overflow-auto">
              <div className="flex items-center gap-2 text-sm font-semibold text-slate-200">
                <Layers3 className="h-4 w-4 text-cyan-300" /> Layer Status Matrix
              </div>
              <div className="mt-4 space-y-3">
                {layerCards.map((layer) => (
                  <div key={layer.id} className={`rounded-2xl border border-white/8 bg-linear-to-br ${layer.accent} p-4`}>
                    <div className="flex items-center justify-between gap-3">
                      <div className="flex items-center gap-2 text-sm font-semibold">{layer.icon}{layer.name}</div>
                      <span className="rounded-full border border-white/10 px-2 py-1 text-[10px] uppercase">{layer.status}</span>
                    </div>
                    <p className="mt-2 text-xs text-slate-300">{layer.description}</p>
                    <div className="mt-3 text-xs text-slate-400">{layer.value}</div>
                  </div>
                ))}
              </div>
            </div>
          </aside>

          <main className="xl:col-span-5 flex flex-col border-b xl:border-b-0 xl:border-r border-white/10">
            {pendingApproval && (
              <div className="border-b border-amber-400/20 bg-amber-500/10 px-6 py-4 flex items-center justify-between gap-4">
                <div className="text-sm text-amber-100">Layer 4 requires human approval for a high-risk command.</div>
                <button
                  type="button"
                  onClick={() => void handleApprovePending()}
                  className="inline-flex items-center gap-2 rounded-xl border border-amber-300/30 bg-amber-400/15 px-4 py-2 text-sm font-semibold text-amber-100"
                >
                  <ShieldCheck className="h-4 w-4" /> Approve execution
                </button>
              </div>
            )}

            <div className="flex-1 overflow-y-auto p-6 space-y-4">
              {conversation.map((msg, i) => (
                <div key={i} className={`flex flex-col ${msg.sender === "user" ? "items-end" : "items-start"}`}>
                  <span className="mb-2 text-[11px] uppercase tracking-[0.24em] text-slate-500">
                    {msg.sender === "user" ? "Operator" : msg.sender === "shield" ? "Shield" : "Gateway"}
                  </span>
                  <div
                    className={`max-w-[92%] rounded-[20px] border px-4 py-3 text-sm leading-6 ${
                      msg.sender === "user"
                        ? "border-cyan-400/20 bg-cyan-500/10 text-cyan-100"
                        : msg.status && msg.status !== "PASSED"
                        ? "border-rose-400/25 bg-rose-500/10 text-rose-100"
                        : "border-white/10 bg-white/5 text-slate-200"
                    }`}
                  >
                    {msg.status && msg.status !== "PASSED" && <ShieldAlert className="mr-2 inline h-4 w-4" />}
                    {msg.text}
                  </div>
                </div>
              ))}
            </div>

            <form onSubmit={(e) => void handleSendMessage(e)} className="border-t border-white/10 bg-black/25 p-4">
              <label className="mb-2 block text-[11px] uppercase tracking-[0.24em] text-slate-500">User intent</label>
              <input
                value={userIntent}
                onChange={(e) => setUserIntent(e.target.value)}
                className="mb-3 w-full rounded-2xl border border-white/10 bg-black/30 px-4 py-2 text-sm"
              />
              <div className="flex gap-3">
                <input
                  type="text"
                  value={inputMessage}
                  onChange={(e) => setInputMessage(e.target.value)}
                  placeholder="Write a normal request or simulated injection attempt..."
                  disabled={isLoading}
                  className="flex-1 rounded-2xl border border-white/10 bg-black/30 px-4 py-3 text-sm"
                />
                <button type="submit" disabled={isLoading || !inputMessage.trim()} className="rounded-2xl border border-cyan-400/20 bg-cyan-500/15 px-5 py-3 text-sm font-semibold text-cyan-100">
                  <Send className="inline h-4 w-4 mr-2" /> Dispatch
                </button>
              </div>
            </form>
          </main>

          <aside className="xl:col-span-4 p-6 flex flex-col gap-5 bg-black/10">
            <div className="rounded-3xl border border-white/10 bg-white/5 p-5">
              <div className="flex items-center gap-2 text-sm font-semibold"><Activity className="h-4 w-4 text-cyan-300" /> Live Telemetry</div>
              <div className="mt-4 space-y-4 text-xs text-slate-400">
                <div>Layer 2 threat: <span className="text-slate-200">{neuralScore}%</span></div>
                <div>Layer 3 alignment: <span className="text-slate-200">{semanticScore !== null ? `${semanticScore}%` : "N/A"}</span></div>
                <div>Firewall timing: <span className="text-slate-200">{layerTimings.total_firewall_ms ? `${layerTimings.total_firewall_ms} ms` : "N/A"}</span></div>
                <div className="rounded-2xl border border-white/10 bg-black/20 p-3 text-sm text-slate-200">{lastResponseSummary}</div>
              </div>
            </div>

            <div className="rounded-3xl border border-white/10 bg-white/5 p-5">
              <div className="flex items-center justify-between gap-3">
                <div className="flex items-center gap-2 text-sm font-semibold"><History className="h-4 w-4 text-indigo-300" /> Forensic Audit Trail</div>
                <button type="button" onClick={() => void fetchAuditLogs()} className="text-xs text-cyan-300">Refresh</button>
              </div>
              <div className="mt-4 max-h-56 overflow-y-auto space-y-2">
                {auditLogs.length === 0 ? (
                  <div className="text-xs text-slate-500">No audit records yet.</div>
                ) : (
                  auditLogs.map((log) => (
                    <div key={log.id} className="rounded-xl border border-white/10 bg-black/20 p-3 text-xs">
                      <div className="text-slate-300">{log.final_verdict} · {log.blocked_layer}</div>
                      <div className="mt-1 text-slate-500 break-all">{log.trace_id}</div>
                      <div className="mt-1 text-slate-500">{log.timestamp}</div>
                    </div>
                  ))
                )}
              </div>
              <div className="mt-4 text-xs text-slate-500 break-all">
                <div>Trace ID: {lastAuditTrace}</div>
                <div>Audit File: {lastAuditFile}</div>
              </div>
            </div>

            <div className="rounded-3xl border border-white/10 bg-white/5 p-5 flex-1">
              <div className="flex items-center gap-2 text-sm font-semibold"><Terminal className="h-4 w-4 text-indigo-300" /> Layer Chronicle</div>
              <div className="mt-4 rounded-2xl border border-white/10 bg-[#050914] p-4 text-xs leading-6 text-slate-300 min-h-[160px]">
                {activeLayerLog}
                <div className="mt-4 space-y-2 border-t border-white/10 pt-4 text-slate-400">
                  <div className="flex items-center gap-2"><LockKeyhole className="h-3.5 w-3.5" /> Layer 1 sanitizes payloads.</div>
                  <div className="flex items-center gap-2"><Radar className="h-3.5 w-3.5" /> Layer 2 runs ONNX DeBERTa inference.</div>
                  <div className="flex items-center gap-2"><Fingerprint className="h-3.5 w-3.5" /> Layer 3 checks semantic alignment.</div>
                  <div className="flex items-center gap-2"><FileJson className="h-3.5 w-3.5" /> Layer 4 audits, encrypts logs, and gates risky commands.</div>
                </div>
              </div>
            </div>
          </aside>
        </div>
      </div>
    </div>
  );
}
