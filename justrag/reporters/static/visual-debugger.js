(function () {
  const tracesEl = document.getElementById("debugger-traces");
  const listEl = document.getElementById("trace-list");
  if (!tracesEl || !listEl) return;
  let traces = [];
  try {
    traces = JSON.parse(tracesEl.textContent || "[]");
  } catch (_err) {
    traces = [];
  }

  const filterVerdict = document.getElementById("filter-verdict");
  const filterSource = document.getElementById("filter-source");
  const filterPattern = document.getElementById("filter-pattern");
  const filterQuery = document.getElementById("filter-query");

  function verdict(trace) {
    const recall = Number((trace.metrics || {}).recall_at_10 || 0);
    if (recall >= 1) return "correct";
    if (recall <= 0) return "failed";
    return "partial";
  }

  function render() {
    const verdictWanted = (filterVerdict && filterVerdict.value) || "";
    const sourceWanted = ((filterSource && filterSource.value) || "").toLowerCase();
    const patternWanted = ((filterPattern && filterPattern.value) || "").toLowerCase();
    const queryWanted = ((filterQuery && filterQuery.value) || "").toLowerCase();
    const filtered = traces.filter((trace) => {
      const v = verdict(trace);
      if (verdictWanted && v !== verdictWanted) return false;
      if (sourceWanted) {
        const hasSource = (trace.retrieved || []).some((c) =>
          String(c.source || "").toLowerCase().includes(sourceWanted),
        );
        if (!hasSource) return false;
      }
      if (queryWanted && !String(trace.query_text || "").toLowerCase().includes(queryWanted)) return false;
      if (patternWanted) {
        const pattern = String(trace.failure_pattern || trace.diagnosis || "other").toLowerCase();
        if (!pattern.includes(patternWanted)) return false;
      }
      return true;
    });
    listEl.innerHTML = filtered
      .map((trace) => {
        const chunks = (trace.retrieved || [])
          .map((c) => `<li>#${c.rank} score=${c.score} ${c.source}<pre>${escapeHtml(String(c.text || ""))}</pre></li>`)
          .join("");
        const pattern = String(trace.failure_pattern || trace.diagnosis || "other");
        return `<article class="trace" data-verdict="${verdict(trace)}" data-pattern="${escapeHtml(pattern)}">
          <h3>${escapeHtml(String(trace.query_text || ""))}</h3>
          <p>query_id=${escapeHtml(String(trace.query_id || ""))} mode=${escapeHtml(String(trace.mode || ""))} pattern=${escapeHtml(pattern)}</p>
          <ul>${chunks}</ul>
        </article>`;
      })
      .join("");
  }

  function escapeHtml(value) {
    return value
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/\"/g, "&quot;")
      .replace(/'/g, "&#039;");
  }

  [filterVerdict, filterSource, filterPattern, filterQuery].forEach((el) => {
    if (el) el.addEventListener("input", render);
  });
  render();
})();
