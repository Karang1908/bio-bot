import { forwardRef, useEffect, useImperativeHandle, useRef, useState } from "react";
import {
  ArrowUp, Brain, Check, ChevronDown, ChevronUp, CircleAlert, CircleStop, Clock, Eraser, Sparkles, X,
} from "lucide-react";
import { api, reportError } from "../lib/api";
import { camera, getState, setState, useStore } from "../lib/store";
import type { PlanOption, ShowStatus, ThinkReply } from "../lib/types";
import { look } from "./theme";

type Plan = Extract<ThinkReply, { kind: "plan" }>;

type Msg =
  | { id: number; role: "user"; text: string }
  | {
      id: number;
      role: "brain";
      state: "thinking" | "tracing" | "ready" | "direct" | "error";
      text?: string;
      plan?: Plan;
      shown: number;
      chosen?: string;
      run?: string;
      result?: ShowStatus["result"];
    };

type BrainMsg = Extract<Msg, { role: "brain" }>;

const REGION_COLOR = ["#34d399", "#60a5fa", "#c084fc", "#fbbf24", "#f472b6", "#fb923c", "#f87171"];
const THINK_MIN_MS = 900;
const THINKING = ["Reading the situation", "Checking where everyone is", "Working out the options", "Weighing them up"];
const TRACE_STEP_MS = 430;

/** Example instructions that make sense for this map and the bodies in it. */
function suggestions(map: string | undefined, bodies: string[]): string[] {
  const has = (k: string) => bodies.includes(k);
  const out: string[] = ["Get the apple"];
  if (has("dog")) out.push("Teach the dog to jump", "Make the dog walk faster");
  if (has("dog") && has("humanoid")) out.push("Dog, follow the humanoid");
  out.push("Find the apple");
  if (has("drone") && map === "open") out.push("Drone, fly to the hills");
  if (map === "open") out.push("Patrol the house");
  out.push("Everyone say hello", "Do a trick");
  return out.slice(0, 6);
}

function Option({ o, msg, onPick }: { o: PlanOption; msg: BrainMsg; onPick: (o: PlanOption) => void }) {
  const chosen = msg.chosen === o.id;
  const locked = !!msg.chosen;
  return (
    <button type="button" className={`option ${chosen ? "is-chosen" : ""} ${o.recommended ? "is-best" : ""}`}
      disabled={locked} onClick={() => onPick(o)} aria-pressed={chosen}>
      <span className="opt-head">
        <span className="opt-id" aria-hidden="true">{o.id}</span>
        <strong>{o.title}</strong>
      </span>
      <span className="opt-badges">
        {o.recommended && <span className="badge best"><Sparkles size={12} aria-hidden="true" /> Recommended</span>}
        {o.tag && <span className="badge">{o.tag}</span>}
      </span>
      <span className="opt-summary">{o.summary}</span>
      <span className="opt-steps">
        {o.steps.slice(0, 4).map((s, i) => <span key={i}>{s}</span>)}
        {o.steps.length > 4 && <span className="muted">+{o.steps.length - 4} more</span>}
      </span>
      <span className="opt-meta">
        <span className="opt-bodies">
          {o.bodies.map((b) => {
            const L = look(b);
            return <L.icon key={b} size={15} style={{ color: L.color }} aria-label={b} />;
          })}
        </span>
        <span><Clock size={12} aria-hidden="true" /> ~{Math.max(1, Math.round(o.eta))} s</span>
        <span className="conf" title="Estimated chance it works">
          <i aria-hidden="true"><b style={{ transform: `scaleX(${o.confidence})` }} /></i>
          {Math.round(o.confidence * 100)}%
        </span>
      </span>
    </button>
  );
}

function RunStatus({ msg, show, onStop }: { msg: BrainMsg; show: ShowStatus | null; onStop: () => void }) {
  if (!msg.run) return null;
  const live = show && show.id === msg.run ? show : null;
  const result = msg.result ?? (live && live.state !== "running" ? live.result : null);
  if (result) {
    return (
      <div className={`run-result ${result.ok ? "ok" : "bad"}`}>
        {result.ok ? <Check size={15} aria-hidden="true" /> : <CircleAlert size={15} aria-hidden="true" />}
        <span>{result.summary}</span>
      </div>
    );
  }
  if (!live) return <div className="run-live muted small">Starting…</div>;
  return (
    <div className="run-live">
      <div className="run-head">
        <span className="spinner" aria-hidden="true" />
        <strong>Running: {live.title}</strong>
        <span className="muted small">{live.elapsed.toFixed(1)} s</span>
        <button type="button" className="btn stop" onClick={onStop}><CircleStop size={14} /> Stop</button>
      </div>
      <ul>
        {Object.entries(live.bodies).map(([k, b]) => {
          const L = look(k);
          return (
            <li key={k}>
              <L.icon size={14} style={{ color: L.color }} aria-hidden="true" />
              <span>{b.done ? "Finished" : b.label}</span>
              <span className="muted small">{Math.min(b.index, b.of)}/{b.of}</span>
            </li>
          );
        })}
      </ul>
    </div>
  );
}

function Thinking() {
  const [i, setI] = useState(0);
  useEffect(() => {
    const t = window.setInterval(() => setI((n) => Math.min(n + 1, THINKING.length - 1)), 2200);
    return () => window.clearInterval(t);
  }, []);
  return (
    <div className="bubble brain thinking">
      <Brain size={16} className="pulse" aria-hidden="true" />
      <span>{THINKING[i]}</span><span className="dots" aria-hidden="true"><i /><i /><i /></span>
    </div>
  );
}

function BrainMessage({ msg, show, onPick, onStop }: {
  msg: BrainMsg; show: ShowStatus | null; onPick: (m: BrainMsg, o: PlanOption) => void; onStop: () => void;
}) {
  if (msg.state === "thinking") return <Thinking />;
  if (msg.state === "direct" || msg.state === "error") {
    return (
      <div className={`bubble brain ${msg.state === "error" ? "error" : ""}`}>
        {msg.state === "error" ? <CircleAlert size={16} aria-hidden="true" /> : <Brain size={16} aria-hidden="true" />}
        <span>{msg.text}</span>
      </div>
    );
  }
  const plan = msg.plan!;
  return (
    <div className="bubble brain plan">
      <div className="plan-intro"><Brain size={16} aria-hidden="true" /><span>{plan.reply}</span></div>
      <ol className="trace">
        {plan.trace.slice(0, msg.shown).map((l, i) => (
          <li key={i}>
            <span className="region" style={{ color: REGION_COLOR[l.group] ?? "#e4e4e7" }}>
              <i style={{ background: REGION_COLOR[l.group] ?? "#e4e4e7" }} />{l.region}
            </span>
            <span>{l.text}</span>
          </li>
        ))}
      </ol>
      {msg.state === "ready" && (
        <>
          <div className="options" role="group" aria-label="Ways to do it">
            {plan.options.map((o) => <Option key={o.id} o={o} msg={msg} onPick={(opt) => onPick(msg, opt)} />)}
          </div>
          <RunStatus msg={msg} show={show} onStop={onStop} />
        </>
      )}
    </div>
  );
}

export interface CommandHandle { focus: () => void }

const CommandBox = forwardRef<CommandHandle>(function CommandBox(_, ref) {
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [msgs, setMsgs] = useState<Msg[]>([]);
  const [open, setOpen] = useState(true);
  const input = useRef<HTMLInputElement>(null);
  const log = useRef<HTMLDivElement>(null);
  const history = useRef<string[]>([]);
  const hIndex = useRef(-1);
  const timers = useRef<number[]>([]);
  const reply = useStore((s) => s.reply);
  const live = useStore((s) => s.link === "open");
  const map = useStore((s) => s.scene?.map?.key);
  const lineup = useStore((s) => s.scene?.lineup);
  const show = useStore((s) => s.status?.show ?? null);

  useImperativeHandle(ref, () => ({ focus: () => input.current?.focus() }), []);
  useEffect(() => () => timers.current.forEach((t) => window.clearTimeout(t)), []);

  const patch = (id: number, p: Partial<BrainMsg>) =>
    setMsgs((all) => all.map((m) => (m.id === id && m.role === "brain" ? { ...m, ...p } : m)));

  // Keep each run's outcome on its own message once the world reports it finished.
  useEffect(() => {
    if (!show || show.state === "running" || !show.result) return;
    setMsgs((all) => all.map((m) => (m.role === "brain" && m.run === show.id && !m.result ? { ...m, result: show.result } : m)));
  }, [show]);

  useEffect(() => {
    const el = log.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [msgs, show?.state]);

  const reveal = (id: number, plan: Plan) => {
    plan.trace.forEach((_, i) => {
      timers.current.push(window.setTimeout(() => patch(id, { shown: i + 1 }), TRACE_STEP_MS * (i + 1)));
    });
    timers.current.push(window.setTimeout(() => patch(id, { state: "ready" }), TRACE_STEP_MS * (plan.trace.length + 1)));
  };

  const send = async (value: string) => {
    const t = value.trim();
    if (!t || busy) return;
    setBusy(true);
    setOpen(true);
    setState({ reply: null });
    history.current = [t, ...history.current.filter((h) => h !== t)].slice(0, 30);
    hIndex.current = -1;
    const now = Date.now();
    const bid = now + 1;
    setMsgs((all) => [...all, { id: now, role: "user", text: t }, { id: bid, role: "brain", state: "thinking", shown: 0 }]);
    setText("");
    const s = getState();
    if (s.brain?.available && !s.dock && window.innerWidth > 820) setState({ dock: "brain" });
    const started = performance.now();
    try {
      const r = await api.think(t, [camera.x, camera.y]);
      const wait = Math.max(0, THINK_MIN_MS - (performance.now() - started));
      await new Promise((res) => window.setTimeout(res, r.kind === "plan" ? wait : 250));
      if (r.kind === "plan") {
        patch(bid, { state: "tracing", plan: r, shown: 0 });
        reveal(bid, r);
      } else {
        patch(bid, { state: "direct", text: r.reply });
      }
    } catch (e) {
      patch(bid, { state: "error", text: (e as Error).message });
    } finally {
      setBusy(false);
    }
  };

  const pick = async (m: BrainMsg, o: PlanOption) => {
    if (!m.plan || m.chosen) return;
    patch(m.id, { chosen: o.id });
    try {
      const r = await api.act(m.plan.id, o.id);
      patch(m.id, { run: r.run });
      const lead = r.bodies[0];
      if (lead) setState({ selected: lead, follow: true });
    } catch (e) {
      patch(m.id, { chosen: undefined });
      reportError(e);
    }
  };

  const stop = () => { api.stopAct().catch(reportError); };

  return (
    <div className="command chat">
      {msgs.length > 0 && (
        <section className={`chat-panel ${open ? "" : "is-collapsed"}`} aria-label="Conversation">
          <header className="chat-head">
            <Brain size={16} aria-hidden="true" />
            <strong>Embodiogenesis</strong>
            <span className="demo-tag">Demo</span>
            <span className="grow" />
            <button type="button" className="icon-btn" aria-label="Clear conversation"
              onClick={() => { timers.current.forEach((x) => window.clearTimeout(x)); timers.current = []; setMsgs([]); }}>
              <Eraser size={16} />
            </button>
            <button type="button" className="icon-btn" aria-label={open ? "Collapse" : "Expand"} onClick={() => setOpen(!open)}>
              {open ? <ChevronDown size={18} /> : <ChevronUp size={18} />}
            </button>
          </header>
          {open && (
            <div className="chat-log" ref={log} aria-live="polite">
              {msgs.map((m) => m.role === "user"
                ? <div key={m.id} className="bubble user">{m.text}</div>
                : <BrainMessage key={m.id} msg={m} show={show} onPick={pick} onStop={stop} />)}
            </div>
          )}
        </section>
      )}
      {reply?.error && (
        <div className="reply error" role="status" aria-live="polite">
          <CircleAlert size={16} aria-hidden="true" />
          <p>{reply.text && <span className="said">“{reply.text}”</span>}{reply.reply}</p>
          <button type="button" className="icon-btn" aria-label="Dismiss" onClick={() => setState({ reply: null })}>
            <X size={16} />
          </button>
        </div>
      )}
      {msgs.length === 0 && (
        <div className="suggestions" aria-label="Examples">
          {suggestions(map, lineup ?? []).map((s) => (
            <button key={s} type="button" className="suggestion" disabled={!live} onClick={() => void send(s)}>{s}</button>
          ))}
        </div>
      )}
      <form className="command-box" onSubmit={(e) => { e.preventDefault(); void send(text); }}>
        <input
          ref={input}
          value={text}
          onChange={(e) => setText(e.target.value)}
          onKeyDown={(e) => {
            if (e.key !== "ArrowUp" && e.key !== "ArrowDown") return;
            const h = history.current;
            if (!h.length) return;
            e.preventDefault();
            hIndex.current = Math.max(-1, Math.min(h.length - 1, hIndex.current + (e.key === "ArrowUp" ? 1 : -1)));
            setText(hIndex.current < 0 ? "" : h[hIndex.current]);
          }}
          placeholder={live ? "Describe a situation or give a goal… e.g. “get the apple”" : "Waiting for the studio server…"}
          aria-label="Situation or goal"
          disabled={!live}
          autoComplete="off"
          spellCheck={false}
        />
        <button type="submit" className="send" aria-label="Send" disabled={!text.trim() || busy || !live}>
          <ArrowUp size={18} />
        </button>
      </form>
    </div>
  );
});

export default CommandBox;
