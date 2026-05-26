import { useEffect, useMemo, useState } from "react";
import AlertTriangle from "lucide-react/dist/esm/icons/alert-triangle.js";
import BarChart3 from "lucide-react/dist/esm/icons/bar-chart-3.js";
import CheckCircle2 from "lucide-react/dist/esm/icons/check-circle-2.js";
import ClipboardList from "lucide-react/dist/esm/icons/clipboard-list.js";
import Database from "lucide-react/dist/esm/icons/database.js";
import Loader2 from "lucide-react/dist/esm/icons/loader-2.js";
import MessageSquare from "lucide-react/dist/esm/icons/message-square.js";
import RotateCcw from "lucide-react/dist/esm/icons/rotate-ccw.js";
import Send from "lucide-react/dist/esm/icons/send.js";
import Server from "lucide-react/dist/esm/icons/server.js";
import ShieldCheck from "lucide-react/dist/esm/icons/shield-check.js";
import Star from "lucide-react/dist/esm/icons/star.js";

const RAW_API_BASE = import.meta.env.VITE_API_BASE_URL || "http://localhost:8000";
const API_BASE = RAW_API_BASE.endsWith("/api/v1") ? RAW_API_BASE : `${RAW_API_BASE.replace(/\/$/, "")}/api/v1`;

const DEFAULT_TASKS = [
  { id: "question_answering", label: "FAQ", description: "Réponse claire à partir du message utilisateur et de la FAQ." },
  { id: "support", label: "Support", description: "Préqualification et orientation vers le bon service." },
  { id: "cybersecurity", label: "Cybersécurité", description: "Bonnes pratiques courtes, prudentes et non alarmistes." },
  { id: "rewriting", label: "Reformulation", description: "Réécriture de messages dans un style choisi." },
  { id: "generation", label: "Génération", description: "Brouillon court et réutilisable." },
  { id: "completion", label: "Complétion", description: "Aide à structurer une idée ou un ticket." }
];

const EXAMPLES = [
  "Comment réinitialiser mon mot de passe Expertisys ?",
  "Comment reconnaître un email de phishing ?",
  "Réécris ce message dans un style professionnel : j'ai un souci avec mon accès et ça marche pas.",
  "Rédige une réponse courte pour informer un client que sa demande a été transmise au support.",
  "Pour améliorer la sécurité des postes utilisateurs, il faut"
];

function buildConversationId() {
  if (crypto?.randomUUID) return crypto.randomUUID();
  return `conv-${Date.now()}`;
}

function App() {
  const [health, setHealth] = useState(null);
  const [tasks, setTasks] = useState(DEFAULT_TASKS);
  const [styles, setStyles] = useState(["professionnel", "simple", "synthétique", "amical", "formel"]);
  const [models, setModels] = useState([]);
  const [evaluation, setEvaluation] = useState(null);
  const [message, setMessage] = useState(EXAMPLES[0]);
  const [task, setTask] = useState("question_answering");
  const [style, setStyle] = useState("professionnel");
  const [useKnowledgeBase, setUseKnowledgeBase] = useState(true);
  const [conversationId, setConversationId] = useState(buildConversationId);
  const [isSending, setIsSending] = useState(false);
  const [isEvaluating, setIsEvaluating] = useState(false);
  const [error, setError] = useState("");
  const [messages, setMessages] = useState([
    {
      id: "welcome",
      role: "assistant",
      content: "Bonjour, je suis l'assistant Expertisys. Je peux aider sur la FAQ, le support de premier niveau, la cybersécurité, la reformulation et la génération courte.",
      meta: { model: "local", grounded: false, safety_flags: [] }
    }
  ]);

  const selectedTask = useMemo(() => tasks.find((item) => item.id === task), [task, tasks]);
  const lastAssistant = [...messages].reverse().find((item) => item.role === "assistant" && item.meta);

  useEffect(() => {
    async function loadInitialData() {
      try {
        const [healthResponse, taskResponse, modelResponse] = await Promise.all([
          fetch(`${API_BASE}/health`),
          fetch(`${API_BASE}/tasks`),
          fetch(`${API_BASE}/evaluation/models`)
        ]);
        if (healthResponse.ok) setHealth(await healthResponse.json());
        if (taskResponse.ok) {
          const payload = await taskResponse.json();
          setTasks(payload.tasks);
          setStyles(payload.styles);
        }
        if (modelResponse.ok) {
          const payload = await modelResponse.json();
          setModels(payload.models);
        }
      } catch {
        setError("Backend indisponible sur le port 8000.");
      }
    }
    loadInitialData();
  }, []);

  async function sendMessage(event) {
    event.preventDefault();
    const trimmed = message.trim();
    if (!trimmed || isSending) return;

    setError("");
    setIsSending(true);
    const userMessage = { id: `user-${Date.now()}`, role: "user", content: trimmed };
    const pendingId = `assistant-${Date.now()}`;
    setMessages((items) => [
      ...items,
      userMessage,
      { id: pendingId, role: "assistant", content: "Analyse en cours...", pending: true, meta: null }
    ]);

    try {
      const response = await fetch(`${API_BASE}/chat`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: trimmed,
          task,
          style,
          conversation_id: conversationId,
          use_knowledge_base: useKnowledgeBase
        })
      });
      if (!response.ok) throw new Error(`Erreur API ${response.status}`);
      const payload = await response.json();
      setConversationId(payload.conversation_id);
      setMessages((items) =>
        items.map((item) =>
          item.id === pendingId
            ? {
                id: pendingId,
                role: "assistant",
                content: payload.answer,
                pending: false,
                meta: payload
              }
            : item
        )
      );
      setMessage("");
    } catch (apiError) {
      setError(apiError.message || "Erreur API.");
      setMessages((items) =>
        items.map((item) =>
          item.id === pendingId
            ? {
                id: pendingId,
                role: "assistant",
                content: "Le backend n'a pas répondu. Vérifiez que l'API FastAPI est démarrée.",
                pending: false,
                meta: { model: "offline", grounded: false, safety_flags: ["api_unavailable"], sources: [], escalate: true }
              }
            : item
        )
      );
    } finally {
      setIsSending(false);
    }
  }

  async function sendFeedback(rating) {
    if (!lastAssistant?.meta?.conversation_id) return;
    await fetch(`${API_BASE}/feedback`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        conversation_id: lastAssistant.meta.conversation_id,
        rating,
        useful: rating >= 4
      })
    }).catch(() => undefined);
  }

  async function runEvaluation() {
    setIsEvaluating(true);
    setError("");
    try {
      const response = await fetch(`${API_BASE}/evaluation/run`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ max_examples: 8 })
      });
      if (!response.ok) throw new Error(`Erreur API ${response.status}`);
      setEvaluation(await response.json());
    } catch (apiError) {
      setError(apiError.message || "Évaluation indisponible.");
    } finally {
      setIsEvaluating(false);
    }
  }

  function resetConversation() {
    setConversationId(buildConversationId());
    setMessages([]);
    setError("");
  }

  return (
    <main className="app-shell">
      <section className="workspace">
        <header className="topbar">
          <div>
            <p className="eyebrow">Expertisys</p>
            <h1>Assistant LLM de support</h1>
          </div>
          <div className="status-strip">
            <span className={health ? "status ok" : "status warn"}>
              {health ? <CheckCircle2 size={16} /> : <AlertTriangle size={16} />}
              API
            </span>
            <span className="status">
              <Server size={16} />
              {health?.model || "google/flan-t5-small"}
            </span>
            <span className="status">
              <Database size={16} />
              {health?.knowledge_entries ?? 0} FAQ
            </span>
          </div>
        </header>

        <div className="layout">
          <section className="conversation-panel">
            <div className="task-row" aria-label="Types de tâche">
              {tasks.map((item) => (
                <button
                  className={item.id === task ? "task-button active" : "task-button"}
                  key={item.id}
                  type="button"
                  onClick={() => setTask(item.id)}
                  title={item.description}
                >
                  {item.label}
                </button>
              ))}
            </div>

            <div className="messages" aria-live="polite">
              {messages.length === 0 ? (
                <div className="empty-state">
                  <MessageSquare size={32} />
                  <span>Nouvelle conversation</span>
                </div>
              ) : (
                messages.map((item) => (
                  <article className={`message ${item.role}`} key={item.id}>
                    <div className="message-content">
                      {item.pending ? <Loader2 className="spin" size={16} /> : null}
                      <p>{item.content}</p>
                    </div>
                    {item.meta ? (
                      <div className="message-meta">
                        <span>{item.meta.model}</span>
                        <span>{item.meta.response_time_ms ?? 0} ms</span>
                        {item.meta.grounded ? <span>FAQ</span> : null}
                        {item.meta.escalate ? <span>Escalade</span> : null}
                      </div>
                    ) : null}
                  </article>
                ))
              )}
            </div>

            {error ? <div className="error-line">{error}</div> : null}

            <form className="composer" onSubmit={sendMessage}>
              <textarea
                value={message}
                onChange={(event) => setMessage(event.target.value)}
                maxLength={2000}
                rows={4}
                placeholder="Message client, demande support ou texte à reformuler"
              />
              <div className="composer-actions">
                <div className="examples">
                  {EXAMPLES.slice(0, 3).map((example) => (
                    <button key={example} type="button" onClick={() => setMessage(example)}>
                      {example}
                    </button>
                  ))}
                </div>
                <div className="action-buttons">
                  <button className="icon-button" type="button" onClick={resetConversation} title="Réinitialiser">
                    <RotateCcw size={18} />
                  </button>
                  <button className="primary-button" type="submit" disabled={isSending}>
                    {isSending ? <Loader2 className="spin" size={18} /> : <Send size={18} />}
                    Envoyer
                  </button>
                </div>
              </div>
            </form>
          </section>

          <aside className="side-panel">
            <section className="control-group">
              <div className="panel-title">
                <ClipboardList size={18} />
                <h2>Paramètres</h2>
              </div>
              <label>
                Tâche
                <select value={task} onChange={(event) => setTask(event.target.value)}>
                  {tasks.map((item) => (
                    <option value={item.id} key={item.id}>
                      {item.label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Style
                <select value={style} onChange={(event) => setStyle(event.target.value)} disabled={task !== "rewriting"}>
                  {styles.map((item) => (
                    <option value={item} key={item}>
                      {item}
                    </option>
                  ))}
                </select>
              </label>
              <label className="toggle">
                <input
                  checked={useKnowledgeBase}
                  onChange={(event) => setUseKnowledgeBase(event.target.checked)}
                  type="checkbox"
                />
                Base FAQ
              </label>
              <p className="small-text">{selectedTask?.description}</p>
            </section>

            <section className="control-group">
              <div className="panel-title">
                <ShieldCheck size={18} />
                <h2>Garde-fous</h2>
              </div>
              <div className="flag-list">
                {(lastAssistant?.meta?.safety_flags || ["aucun_signal"]).map((flag) => (
                  <span key={flag}>{flag}</span>
                ))}
              </div>
              <div className="feedback-row" aria-label="Feedback">
                {[1, 2, 3, 4, 5].map((rating) => (
                  <button key={rating} type="button" onClick={() => sendFeedback(rating)} title={`${rating}/5`}>
                    <Star size={17} />
                  </button>
                ))}
              </div>
            </section>

            <section className="control-group">
              <div className="panel-title">
                <Database size={18} />
                <h2>Sources</h2>
              </div>
              <div className="sources">
                {(lastAssistant?.meta?.sources || []).length === 0 ? (
                  <p className="small-text">Aucune source FAQ associée.</p>
                ) : (
                  lastAssistant.meta.sources.map((source) => (
                    <div className="source-item" key={source.id}>
                      <strong>{source.title}</strong>
                      <span>{Math.round(source.score * 100)} %</span>
                    </div>
                  ))
                )}
              </div>
            </section>
          </aside>
        </div>
      </section>

      <section className="evaluation-band">
        <div className="evaluation-header">
          <div>
            <p className="eyebrow">Sélection modèle</p>
            <h2>Comparaison du rapport</h2>
          </div>
          <button className="secondary-button" type="button" onClick={runEvaluation} disabled={isEvaluating}>
            {isEvaluating ? <Loader2 className="spin" size={18} /> : <BarChart3 size={18} />}
            Évaluer
          </button>
        </div>
        <div className="model-grid">
          {models.map((model) => (
            <article className={model.decision === "retained" ? "model-card retained" : "model-card"} key={model.name}>
              <div>
                <h3>{model.name}</h3>
                <p>{model.architecture}</p>
              </div>
              <div className="scores">
                <span>Q {model.expected_quality}/5</span>
                <span>V {model.expected_speed}/5</span>
                <span>S {model.cybersecurity_fit}/5</span>
              </div>
              <p>{model.justification}</p>
            </article>
          ))}
        </div>
        {evaluation ? (
          <div className="evaluation-result">
            <strong>{evaluation.model}</strong>
            <span>Score global {evaluation.global_score}/5</span>
            <span>Latence moyenne {evaluation.average_response_time_ms} ms</span>
            <span>{evaluation.decision}</span>
          </div>
        ) : null}
      </section>
    </main>
  );
}

export default App;
