// Explicit, development-only language learning UI. Never installs weights.
// Language-weight acceptance is guidance, not part of the code-skill installer.
async function loadLanguageForgeAcceptance() {
  const status = document.getElementById("languageForgeAcceptanceStatus");
  const list = document.getElementById("languageForgeAcceptanceStages");
  if (!status || !list) return;
  try {
    const response = await fetch("/api/evo/language-acceptance", { cache: "no-store" });
    if (!response.ok) throw new Error("contract unavailable");
    const payload = await response.json();
    if (!Array.isArray(payload.contract?.stages) || payload.assessment?.may_install_weights !== false) {
      throw new Error("invalid contract");
    }
    status.textContent = "승격 보류: 증빙 없는 기준은 합격이 아닙니다. 자동 가중치 장착 없음.";
    list.replaceChildren();
    for (const stage of payload.contract.stages) {
      const row = document.createElement("li");
      const title = document.createElement("strong");
      title.textContent = `${stage.id} ${stage.name}`;
      const requirements = document.createElement("div");
      requirements.textContent = stage.description_ko || "기준 설명이 없습니다. 확인 전 승격 보류.";
      const technical = document.createElement("details");
      const technicalTitle = document.createElement("summary");
      technicalTitle.textContent = "제출할 증빙 항목 자세히";
      const technicalItems = document.createElement("ul");
      for (const item of stage.required) {
        const li = document.createElement("li");
        li.textContent = item;
        technicalItems.append(li);
      }
      technical.append(technicalTitle, technicalItems);
      row.append(title, requirements, technical);
      list.append(row);
    }
  } catch (_) {
    status.textContent = "합격 계약을 확인할 수 없습니다. 승격은 보류됩니다.";
  }
}
void loadLanguageForgeAcceptance();

// Explicit development-only training, separate from heartbeat and code skill XP.
const languageStart = document.getElementById("btnLanguageWorkshopStart");
const languageStatus = document.getElementById("languageWorkshopStatus");
const languageResults = document.getElementById("languageWorkshopResults");
let languagePoll = null;
async function refreshLanguageWorkshop() {
  if (!languageStatus) return;
  try {
    const response = await fetch("/api/evo/language-workshop", { cache: "no-store" });
    if (!response.ok) throw new Error("status unavailable");
    const job = await response.json();
    if (job.model_installed !== false || job.promotion_eligible !== false ||
        !["idle", "running", "complete", "failed", "stopped"].includes(job.status) ||
        (job.status === "complete" && !Array.isArray(job.development_results))) {
      throw new Error("unexpected training or installation status");
    }
    const progress = (job.progress || []).map(p => `${p.state_weight}${p.stop_state_encoder ? " (상태→인코더 차단)" : p.project_conflict ? " (충돌 기울기 완화)" : ""}: ${p.updates}/80회`).join(" · ");
    const failure = job.status === "failed" ? ` · 오류: ${job.receipt_status || job.error || `실행 종료 ${job.exit_code ?? '미확인'}`}` : "";
    languageStatus.textContent = `상태: ${job.status}${job.restored_receipt ? " (이전 실행 기록)" : ""}${failure} ${progress}. 운영 모델 장착: 아니요.`;
    languageStart.disabled = job.status === "running";
    languageResults.replaceChildren();
    for (const item of job.development_results || []) {
      const line = document.createElement("p");
      line.textContent = `상태 비중 ${item.state_weight}${item.stop_state_encoder ? " · 공유 인코더 차단" : item.project_conflict ? " · 충돌 기울기 완화" : ""}: 이미 본 개발군 동시 정답 ${item.dev_joint}/${item.dev_total}, 개발 반례 ${item.probe_joint}/${item.probe_total}. 판정: ${item.policy_decision}. 독립평가 아님.`;
      languageResults.append(line);
    }
    if (job.status === "running" && !languagePoll) {
      languagePoll = setInterval(() => { void refreshLanguageWorkshop(); }, 3000);
    } else if (job.status !== "running" && languagePoll) {
      clearInterval(languagePoll); languagePoll = null;
    }
  } catch (_) {
    languageStatus.textContent = "훈련 상태 또는 장착 여부를 확인할 수 없습니다. 승격 보류.";
    languageStart.disabled = true;
    languageResults.replaceChildren();
  }
}
if (languageStart) languageStart.addEventListener("click", async () => {
  if (!window.confirm("작성자 개발 사례로 네 조건의 모델을 실제 훈련합니다. 약 1~2분, 새 문제 성능 인증·운영 장착은 하지 않습니다. 진행할까요?")) return;
  languageStart.disabled = true;
  try {
    const response = await fetch("/api/evo/language-workshop/start", {
      method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ confirm_development_only: true })
    });
    if (!response.ok) {
      const problem = await response.json().catch(() => ({}));
      throw new Error(problem.error || `start rejected (${response.status})`);
    }
    await refreshLanguageWorkshop();
  } catch (error) {
    // A rejected/uncertain POST might still have started elsewhere. Recheck the
    // server; never blindly re-enable the button after a network or 409 error.
    await refreshLanguageWorkshop();
    languageStatus.textContent += ` 시작 요청: ${error.message}`;
  }
});
void refreshLanguageWorkshop();
