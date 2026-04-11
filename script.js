const state = {
  siteData: null,
  selected: {
    city: "",
    battingTeam: "",
    bowlingTeam: "",
  },
};

function $(id) {
  return document.getElementById(id);
}

function setText(id, value) {
  $(id).textContent = value;
}

function setPickerLabel(key, value) {
  const label = document.querySelector(`[data-value="${key}"]`);
  if (label) {
    label.textContent = value || `Select ${key === "city" ? "city" : key === "battingTeam" ? "batting team" : "bowling team"}`;
  }
}

function closeAllPickers() {
  document.querySelectorAll(".custom-picker").forEach((picker) => picker.classList.remove("open"));
}

function openPicker(key) {
  closeAllPickers();
  const picker = document.querySelector(`.custom-picker[data-picker="${key}"]`);
  if (picker) {
    picker.classList.add("open");
  }
}

function buildPickerMenu(key, options) {
  const menu = $(`${key}-menu`);
  menu.innerHTML = "";

  options.forEach((option) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "picker-option";
    if (state.selected[key] === option) {
      button.classList.add("active");
    }
    button.textContent = option;
    button.addEventListener("click", () => {
      state.selected[key] = option;
      setPickerLabel(key, option);
      if (key === "battingTeam") {
        if (state.selected.bowlingTeam === option) {
          state.selected.bowlingTeam = "";
          setPickerLabel("bowlingTeam", "");
        }
        renderBowlingMenu();
      } else {
        renderPickers();
      }
      closeAllPickers();
    });
    menu.appendChild(button);
  });
}

function renderBowlingMenu() {
  const teams = state.siteData.teams.filter((team) => team !== state.selected.battingTeam);
  buildPickerMenu("bowlingTeam", teams);
}

function renderPickers() {
  buildPickerMenu("city", state.siteData.cities);
  buildPickerMenu("battingTeam", state.siteData.teams);
  renderBowlingMenu();
}

function resetDashboard() {
  setText("favorite-team", "Waiting for input");
  setText("win-pct", "--%");
  setText("runs-left", "--");
  setText("rrr", "--");
  setText("resources", "--");
  setText("hero-matchup", "Build a live chase scenario");
  setText("hero-story", "Start with the match controls below. Nothing is prefilled into the prediction engine until you ask for it.");
  setText("story-headline", "No prediction yet.");
  setText("story-detail", "Choose the teams, city, and live chase values above, then generate the match view.");
  setText("crr", "--");
  setText("pressure", "--");
  setText("projected-score", "--");
  setText("last-five-need", "--");
  setText("balls-per-boundary", "Boundary rhythm: --");
  setText("story-chip", "Waiting");
  $("win-meter").style.width = "0%";
  $("projection-chart").innerHTML = "";
}

function renderVenueDirectory(items) {
  $("venue-directory").innerHTML = items
    .map(
      (item) => `
        <article class="venue-card">
          <span>${item.city}</span>
          <strong>${item.stadium}</strong>
          <p>${item.tag}</p>
          <p>${item.detail}</p>
        </article>
      `,
    )
    .join("");
}

function renderTeamProfiles(items) {
  const currentTeams = new Set([
    "Chennai Super Kings",
    "Delhi Capitals",
    "Kolkata Knight Riders",
    "Mumbai Indians",
    "Punjab Kings",
    "Rajasthan Royals",
    "Royal Challengers Bengaluru",
    "Sunrisers Hyderabad",
    "Gujarat Titans",
    "Lucknow Super Giants",
  ]);

  $("team-profiles").innerHTML = items
    .filter((item) => currentTeams.has(item.team))
    .sort((a, b) => a.team.localeCompare(b.team))
    .map(
      (item) => `
        <article class="profile-card">
          <span>${item.team}</span>
          <strong>Home ${Number(item.home_win_percentage).toFixed(1)}% | Away ${Number(item.away_win_percentage).toFixed(1)}%</strong>
          <p>${item.home_matches} home matches, ${item.away_matches} away matches in the historical dataset.</p>
        </article>
      `,
    )
    .join("");
}

function renderProjection(projection) {
  const svg = $("projection-chart");
  const width = 520;
  const height = 240;
  const padding = 24;

  if (!projection?.length) {
    svg.innerHTML = "";
    return;
  }

  const xMin = projection[0].over;
  const xMax = projection[projection.length - 1].over || xMin + 1;
  const yMin = 0;
  const yMax = 100;

  const points = projection
    .map((point) => {
      const x = padding + ((point.over - xMin) / Math.max(xMax - xMin, 1)) * (width - padding * 2);
      const y = height - padding - ((point.winChance - yMin) / (yMax - yMin)) * (height - padding * 2);
      return `${x},${y}`;
    })
    .join(" ");

  const circles = projection
    .map((point) => {
      const x = padding + ((point.over - xMin) / Math.max(xMax - xMin, 1)) * (width - padding * 2);
      const y = height - padding - ((point.winChance - yMin) / (yMax - yMin)) * (height - padding * 2);
      return `<circle cx="${x}" cy="${y}" r="4" fill="#d7a445"></circle>`;
    })
    .join("");

  svg.innerHTML = `
    <defs>
      <linearGradient id="lineGradient" x1="0%" x2="100%">
        <stop offset="0%" stop-color="#8f6a2d"></stop>
        <stop offset="100%" stop-color="#1e3655"></stop>
      </linearGradient>
    </defs>
    <rect x="0" y="0" width="${width}" height="${height}" rx="18" fill="rgba(19,34,56,0.03)"></rect>
    <line x1="${padding}" y1="${height - padding}" x2="${width - padding}" y2="${height - padding}" stroke="rgba(19,34,56,0.15)"></line>
    <line x1="${padding}" y1="${padding}" x2="${padding}" y2="${height - padding}" stroke="rgba(19,34,56,0.15)"></line>
    <polyline fill="none" stroke="url(#lineGradient)" stroke-width="4" points="${points}"></polyline>
    ${circles}
  `;
}

function renderPrediction(result) {
  setText("favorite-team", result.favoriteTeam);
  setText("win-pct", `${result.chasingWinPct.toFixed(1)}%`);
  setText("runs-left", String(result.runsLeft));
  setText("rrr", result.requiredRunRate.toFixed(2));
  setText("resources", `${result.resourceScore}/100`);
  setText("hero-matchup", `${state.selected.battingTeam} vs ${state.selected.bowlingTeam}`);
  setText("hero-story", result.story.detail);
  setText("story-headline", result.story.headline);
  setText("story-detail", result.story.detail);
  setText("crr", result.currentRunRate.toFixed(2));
  setText("pressure", result.pressure.toFixed(2));
  setText("projected-score", String(result.projectedFinalScore));
  setText("last-five-need", String(result.lastFiveOversNeed));
  setText("balls-per-boundary", `Boundary rhythm: ${result.ballsPerBoundary || 0} balls per four`);
  setText("story-chip", "Live");
  $("win-meter").style.width = `${result.chasingWinPct}%`;
  renderProjection(result.projection);
}

function getNumberValue(id) {
  const raw = $(id).value.trim();
  return raw === "" ? NaN : Number(raw);
}

function validateForm() {
  if (!state.selected.city || !state.selected.battingTeam || !state.selected.bowlingTeam) {
    throw new Error("Please choose city, batting team, and bowling team.");
  }
  if (state.selected.battingTeam === state.selected.bowlingTeam) {
    throw new Error("Batting and bowling teams must be different.");
  }

  const target = getNumberValue("target");
  const score = getNumberValue("score");
  const oversCompleted = getNumberValue("oversCompleted");
  const ballsInOver = getNumberValue("ballsInOver");
  const wicketsFallen = getNumberValue("wicketsFallen");

  if ([target, score, oversCompleted, ballsInOver, wicketsFallen].some((value) => Number.isNaN(value))) {
    throw new Error("Please fill every numeric field.");
  }

  return { target, score, oversCompleted, ballsInOver, wicketsFallen };
}

async function submitPrediction(event) {
  event.preventDefault();
  $("form-error").textContent = "";
  $("predict-button").disabled = true;
  $("predict-button").textContent = "Building match view...";

  try {
    const values = validateForm();
    const payload = {
      city: state.selected.city,
      battingTeam: state.selected.battingTeam,
      bowlingTeam: state.selected.bowlingTeam,
      target: values.target,
      score: values.score,
      oversCompleted: values.oversCompleted,
      ballsInOver: values.ballsInOver,
      wicketsFallen: values.wicketsFallen,
    };

    const response = await fetch("/api/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const data = await response.json();
    if (!response.ok || !data.ok) {
      throw new Error(data.error || "Prediction failed.");
    }
    renderPrediction(data);
  } catch (error) {
    $("form-error").textContent = error.message;
  } finally {
    $("predict-button").disabled = false;
    $("predict-button").textContent = "Generate Match View";
  }
}

function clearForm() {
  state.selected = { city: "", battingTeam: "", bowlingTeam: "" };
  setPickerLabel("city", "");
  setPickerLabel("battingTeam", "");
  setPickerLabel("bowlingTeam", "");
  ["target", "score", "oversCompleted", "ballsInOver", "wicketsFallen"].forEach((id) => {
    $(id).value = "";
  });
  $("form-error").textContent = "";
  renderPickers();
  closeAllPickers();
  resetDashboard();
}

function attachPickerEvents() {
  ["city", "battingTeam", "bowlingTeam"].forEach((key) => {
    document.querySelector(`[data-trigger="${key}"]`).addEventListener("click", () => {
      const picker = document.querySelector(`.custom-picker[data-picker="${key}"]`);
      if (picker.classList.contains("open")) {
        picker.classList.remove("open");
      } else {
        openPicker(key);
      }
    });
  });

  document.addEventListener("click", (event) => {
    if (!event.target.closest(".custom-picker")) {
      closeAllPickers();
    }
  });
}

async function init() {
  const response = await fetch("/site_data.json");
  state.siteData = await response.json();

  setText("historical-window", `${state.siteData.historicalWindow.from} to ${state.siteData.historicalWindow.to}`);
  renderVenueDirectory(state.siteData.venueDirectory);
  renderTeamProfiles(state.siteData.teamProfiles);
  renderPickers();
  attachPickerEvents();
  resetDashboard();

  $("predict-form").addEventListener("submit", submitPrediction);
  $("clear-button").addEventListener("click", clearForm);
}

init().catch((error) => {
  $("form-error").textContent = `Could not load app data: ${error.message}`;
});
