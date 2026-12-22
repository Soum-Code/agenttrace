const STEPS = [
  ["Score every step", "Four signals per step are fused into a hallucination score."],
  ["Compare with the labels", "Each step is marked caught, missed, a false alarm, or clean."],
  ["Propose a fix", "A prototype corrector suggests replacement text for flagged steps."],
];

/** Empty state. The artwork is decorative and carries no data. */
export default function Hero() {
  return (
    <section className="hero">
      <svg className="hero-art" viewBox="0 0 520 130" aria-hidden="true">
        <defs>
          <linearGradient id="hero-line" x1="0" y1="0" x2="1" y2="0">
            <stop offset="0" stopColor="#5b9bff" />
            <stop offset="1" stopColor="#8b7cf6" />
          </linearGradient>
        </defs>
        {[48, 138, 228, 318, 408].map((x, i) => (
          <rect
            key={x}
            x={x - 14}
            y={128 - [30, 22, 92, 56, 34][i]}
            width="28"
            height={[30, 22, 92, 56, 34][i]}
            rx="6"
            fill={["#34d399", "#34d399", "#f87171", "#fbbf24", "#64748b"][i]}
            opacity="0.35"
          />
        ))}
        <path
          d="M48 62 138 70 228 22 318 48 408 66 490 40"
          fill="none"
          stroke="url(#hero-line)"
          strokeWidth="2.5"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
        {[
          [48, 62, "#34d399"],
          [138, 70, "#34d399"],
          [228, 22, "#f87171"],
          [318, 48, "#fbbf24"],
          [408, 66, "#64748b"],
        ].map(([x, y, c]) => (
          <circle key={String(x)} cx={x} cy={y} r="6" style={{ fill: "var(--bg)" }} stroke={String(c)} strokeWidth="3" />
        ))}
      </svg>
      <h2>Find the step where an agent goes wrong</h2>
      <p>
        AgentTrace scores each step of an agent run for hallucination risk and checks the result against
        the trajectory's labels. Pick a stored scenario to see it.
      </p>
      <ul className="how">
        {STEPS.map(([title, body], i) => (
          <li key={title}>
            <span>{i + 1}</span>
            <strong>{title}</strong>
            <p>{body}</p>
          </li>
        ))}
      </ul>
    </section>
  );
}
