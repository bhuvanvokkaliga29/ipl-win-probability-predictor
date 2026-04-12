const state = {
  siteData: null,
  selected: {
    city: "",
    battingTeam: "",
    bowlingTeam: "",
  },
};

const VENUE_IMAGES = {
  Ahmedabad: "https://commons.wikimedia.org/wiki/Special:FilePath/Narendra%20Modi%20Stadium%20view.jpg",
  Bengaluru: "https://commons.wikimedia.org/wiki/Special:FilePath/M.%20Chinnaswamy%20Stadium%20Bengaluru.jpg",
  Chennai: "https://commons.wikimedia.org/wiki/Special:FilePath/MA%20Chidambaram%20Stadium%20panaroma.jpg",
  Kolkata: "https://commons.wikimedia.org/wiki/Special:FilePath/Eden%20Gardens%20under%20floodlights.jpg",
  Mumbai: "https://commons.wikimedia.org/wiki/Special:FilePath/Wankhede%20Stadium%20%2886312941%29.jpeg",
  Hyderabad: "https://commons.wikimedia.org/wiki/Special:FilePath/Rajiv%20Gandhi%20International%20Cricket%20Stadium.jpg",
};

const TEAM_CODES = {
  "Chennai Super Kings": "CSK",
  "Delhi Capitals": "DC",
  "Gujarat Titans": "GT",
  "Kolkata Knight Riders": "KKR",
  "Lucknow Super Giants": "LSG",
  "Mumbai Indians": "MI",
  "Punjab Kings": "PBKS",
  "Rajasthan Royals": "RR",
  "Royal Challengers Bengaluru": "RCB",
  "Sunrisers Hyderabad": "SRH",
};

function $(id) {
  return document.getElementById(id);
}

function setText(id, value) {
  const node = $(id);
  if (node) {
    node.textContent = value;
  }
}

function setPickerLabel(key, value) {
  const label = document.querySelector(`[data-value="${key}"]`);
  if (label) {
    label.textContent =
      value || `Select ${key === "city" ? "city" : key === "battingTeam" ? "batting team" : "bowling team"}`;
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
      renderPreMatchCards();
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

function getVenueInfo(city) {
  return state.siteData.venueDirectory.find((item) => item.city === city) || null;
}

function teamIsAtHome(team, city) {
  return Boolean(state.siteData?.teamHomeCities?.[team]?.includes(city));
}

function getTeamProfile(team) {
  return state.siteData.teamProfiles.find((item) => item.team === team) || null;
}

function getTeamMode(team, city) {
  if (!team) {
    return "--";
  }

  const profile = getTeamProfile(team);
  const homeSide = teamIsAtHome(team, city);
  if (!profile) {
    return homeSide ? "Home lean" : "Travel mode";
  }

  const winRate = homeSide ? Number(profile.home_win_percentage) : Number(profile.away_win_percentage);
  const tone = winRate >= 58 ? "strong" : winRate >= 48 ? "steady" : "fragile";
  return `${homeSide ? "Home" : "Away"} ${tone}`;
}

function getVenuePressureText(city, battingTeam, bowlingTeam) {
  if (!city) {
    return "--";
  }

  if (teamIsAtHome(battingTeam, city)) {
    return `${battingTeam.split(" ")[0]} know this ground`;
  }
  if (teamIsAtHome(bowlingTeam, city)) {
    return `${bowlingTeam.split(" ")[0]} bowl with venue comfort`;
  }
  return "Neutral conditions";
}

function getParScore(city) {
  return state.siteData?.parScores?.[city] || 180;
}

function getTeamCode(team, fallback) {
  return TEAM_CODES[team] || fallback;
}

function setPosterImage(city) {
  const poster = $("poster-card");
  const image = VENUE_IMAGES[city] || VENUE_IMAGES.Mumbai;
  if (poster) {
    poster.style.background = `
      linear-gradient(180deg, rgba(0, 0, 0, 0.58), rgba(0, 0, 0, 0.7)),
      linear-gradient(135deg, rgba(214, 16, 40, 0.16), transparent 36%),
      url("${image}") center/cover no-repeat
    `;
  }
}

function renderTeamMarks() {
  const battingTeam = state.selected.battingTeam || "Batting team";
  const bowlingTeam = state.selected.bowlingTeam || "Bowling team";
  setText("batting-mark-code", getTeamCode(state.selected.battingTeam, "BAT"));
  setText("bowling-mark-code", getTeamCode(state.selected.bowlingTeam, "BWL"));
  setText("batting-mark-name", battingTeam);
  setText("bowling-mark-name", bowlingTeam);
}

function renderPreMatchCards() {
  const city = state.selected.city;
  const battingTeam = state.selected.battingTeam;
  const bowlingTeam = state.selected.bowlingTeam;
  const venue = getVenueInfo(city);

  setText("venue-chip", city ? "Venue active" : "Venue ready");
  setText("venue-name", venue ? venue.stadium : "Pick a stadium city to unlock venue context.");
  setText(
    "venue-detail",
    venue
      ? `${venue.detail} ${venue.tag}. This card adapts using the stadium and both teams you choose.`
      : "Venue trends, home comfort, and chase notes will appear here as soon as you choose the city and teams.",
  );
  setText("batting-context", getTeamMode(battingTeam, city));
  setText("bowling-context", getTeamMode(bowlingTeam, city));
  setText("venue-pressure", getVenuePressureText(city, battingTeam, bowlingTeam));
  setText("par-score", city ? `${getParScore(city)} target zone` : "--");
  setText("hero-banner-title", city ? `${city} stadium read` : "Venue-first dashboard");
  setText("stadium-tagline", city ? `${city} under lights` : "Match-night atmosphere");
  setText(
    "hero-banner-copy",
    city
      ? `This setup reacts to ${city}, the batting side, and the bowling side so the prediction feels match-specific instead of generic.`
      : "Select a city to preview the stadium atmosphere, venue pressure, and team comfort notes.",
  );
  setText(
    "poster-caption",
    city
      ? `${city} is now driving the hero atmosphere with venue-led context and a sharper match-day presentation.`
      : "Stadium-aware prediction design with stronger contrast, cleaner hierarchy, and a more premium match-day feel.",
  );
  setPosterImage(city);
  renderTeamMarks();

  renderMatchupMeter();
}

function resetDashboard() {
  setText("favorite-team", "Waiting for input");
  setText("prediction-lens", "Stadium, teams, chase pressure");
  setText("win-pct", "Waiting");
  setText("runs-left", "--");
  setText("rrr", "--");
  setText("resources", "--");
  setText("hero-matchup", "Build a live chase scenario");
  setText("hero-story", "Start with the stadium, batting side, bowling side, and chase details below to generate a sharper live match view.");
  setText("story-headline", "No prediction yet.");
  setText("story-detail", "Choose the teams, city, and live chase values above, then generate the match view.");
  setText("crr", "--");
  setText("pressure", "--");
  setText("projected-score", "--");
  setText("last-five-need", "--");
  setText("balls-per-boundary", "Boundary rhythm: --");
  setText("story-chip", "Waiting");
  setText("pressure-summary", "Pressure balance: --");
  $("win-meter").style.width = "0%";
  $("projection-chart").innerHTML = "";
  $("pressure-graph").innerHTML = "";
  $("phase-breakdown").innerHTML = "";
  renderPreMatchCards();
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
  const currentTeams = new Set(state.siteData.teams);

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
  const points = projection
    .map((point) => {
      const x = padding + ((point.over - xMin) / Math.max(xMax - xMin, 1)) * (width - padding * 2);
      const y = height - padding - (point.winChance / 100) * (height - padding * 2);
      return `${x},${y}`;
    })
    .join(" ");

  const areaPoints = `${padding},${height - padding} ${points} ${width - padding},${height - padding}`;
  const circles = projection
    .map((point) => {
      const x = padding + ((point.over - xMin) / Math.max(xMax - xMin, 1)) * (width - padding * 2);
      const y = height - padding - (point.winChance / 100) * (height - padding * 2);
      return `<circle cx="${x}" cy="${y}" r="4" fill="#ff334e"></circle>`;
    })
    .join("");

  svg.innerHTML = `
    <defs>
      <linearGradient id="winLineGradient" x1="0%" x2="100%">
        <stop offset="0%" stop-color="#ff98a7"></stop>
        <stop offset="100%" stop-color="#ff334e"></stop>
      </linearGradient>
      <linearGradient id="winAreaGradient" x1="0%" x2="0%" y1="0%" y2="100%">
        <stop offset="0%" stop-color="rgba(255, 51, 78, 0.34)"></stop>
        <stop offset="100%" stop-color="rgba(255, 51, 78, 0.02)"></stop>
      </linearGradient>
    </defs>
    <rect x="0" y="0" width="${width}" height="${height}" rx="18" fill="rgba(255,255,255,0.02)"></rect>
    <line x1="${padding}" y1="${height - padding}" x2="${width - padding}" y2="${height - padding}" stroke="rgba(255,255,255,0.12)"></line>
    <line x1="${padding}" y1="${padding}" x2="${padding}" y2="${height - padding}" stroke="rgba(255,255,255,0.12)"></line>
    <polygon points="${areaPoints}" fill="url(#winAreaGradient)"></polygon>
    <polyline fill="none" stroke="url(#winLineGradient)" stroke-width="4" points="${points}"></polyline>
    ${circles}
  `;
}

function renderPressureGraph(result) {
  const svg = $("pressure-graph");
  const width = 520;
  const height = 240;
  const padding = 24;
  const values = [
    { label: "Current RR", value: result.currentRunRate, color: "#ff7a8d" },
    { label: "Req RR", value: result.requiredRunRate, color: "#ff334e" },
    { label: "Pressure", value: Math.max(result.pressure, 0), color: "#ffc06b" },
    { label: "Resources", value: result.resourceScore / 8, color: "#f2f2f2" },
  ];
  const maxValue = Math.max(...values.map((item) => item.value), 1);
  const slotWidth = (width - padding * 2) / values.length;

  const bars = values
    .map((item, index) => {
      const x = padding + index * slotWidth + 18;
      const barWidth = slotWidth - 36;
      const barHeight = (item.value / maxValue) * (height - padding * 2 - 28);
      const y = height - padding - barHeight;
      return `
        <rect x="${x}" y="${y}" width="${barWidth}" height="${barHeight}" rx="12" fill="${item.color}"></rect>
        <text x="${x + barWidth / 2}" y="${height - 6}" text-anchor="middle" fill="#c8b9b5" font-size="12">${item.label}</text>
        <text x="${x + barWidth / 2}" y="${y - 8}" text-anchor="middle" fill="#f7f2ef" font-size="12">${item.value.toFixed(1)}</text>
      `;
    })
    .join("");

  svg.innerHTML = `
    <rect x="0" y="0" width="${width}" height="${height}" rx="18" fill="rgba(255,255,255,0.02)"></rect>
    <line x1="${padding}" y1="${height - padding}" x2="${width - padding}" y2="${height - padding}" stroke="rgba(255,255,255,0.12)"></line>
    ${bars}
  `;

  const pressureTone =
    result.pressure <= 0.3 ? "Chasing side calm" : result.pressure <= 1.8 ? "Balanced but tense" : "Bowling side applying squeeze";
  setText("pressure-summary", `Pressure balance: ${pressureTone}`);
}

function renderPhaseBreakdown(result) {
  const ballsLeft = result.ballsLeft;
  const runsLeft = result.runsLeft;
  const oversLeft = ballsLeft / 6;

  const phases = [
    { name: "Next 2 overs", overs: Math.min(2, oversLeft), note: "Short-term release valve" },
    { name: "Middle push", overs: Math.min(3, Math.max(oversLeft - 2, 0)), note: "Keep the chase stable" },
    { name: "Finish zone", overs: Math.max(oversLeft - 5, 0), note: "Closing burst required" },
  ].map((phase) => {
    const phaseRuns = oversLeft ? Math.round((runsLeft * phase.overs) / oversLeft) : 0;
    const phaseRate = phase.overs ? phaseRuns / phase.overs : 0;
    return {
      ...phase,
      phaseRuns,
      phaseRate,
      width: Math.min((phaseRuns / Math.max(runsLeft, 1)) * 100, 100),
    };
  });

  $("phase-breakdown").innerHTML = phases
    .map(
      (phase) => `
        <article class="phase-card">
          <span>${phase.name}</span>
          <strong>${phase.phaseRuns} runs</strong>
          <p>${phase.note}. Ask: ${phase.phaseRate.toFixed(1)} runs per over.</p>
          <div class="phase-bar"><div style="width:${phase.width}%"></div></div>
        </article>
      `,
    )
    .join("");
}

function renderMatchupMeter(result = null) {
  const battingTeam = state.selected.battingTeam || "Batting team";
  const bowlingTeam = state.selected.bowlingTeam || "Bowling team";
  const city = state.selected.city;
  const battingProfile = getTeamProfile(state.selected.battingTeam);
  const bowlingProfile = getTeamProfile(state.selected.bowlingTeam);

  const battingBase = battingProfile
    ? teamIsAtHome(state.selected.battingTeam, city)
      ? Number(battingProfile.home_win_percentage)
      : Number(battingProfile.away_win_percentage)
    : 50;
  const bowlingBase = bowlingProfile
    ? teamIsAtHome(state.selected.bowlingTeam, city)
      ? Number(bowlingProfile.home_win_percentage)
      : Number(bowlingProfile.away_win_percentage)
    : 50;
  const liveBatting = result ? result.chasingWinPct : battingBase;
  const liveBowling = result ? result.bowlingWinPct : bowlingBase;

  const rows = [
    {
      label: "Form edge",
      leftLabel: battingTeam,
      rightLabel: bowlingTeam,
      leftValue: Math.min(Math.max(liveBatting, 0), 100),
      rightValue: Math.min(Math.max(liveBowling, 0), 100),
    },
    {
      label: "Venue comfort",
      leftLabel: getTeamMode(state.selected.battingTeam, city),
      rightLabel: getTeamMode(state.selected.bowlingTeam, city),
      leftValue: Math.min(Math.max(battingBase, 0), 100),
      rightValue: Math.min(Math.max(bowlingBase, 0), 100),
    },
    {
      label: "Pressure handling",
      leftLabel: result ? `Need ${result.requiredRunRate.toFixed(1)}` : "Awaiting chase",
      rightLabel: result ? `Defend ${result.runsLeft}` : "Awaiting chase",
      leftValue: result ? Math.max(100 - result.pressure * 12, 10) : 50,
      rightValue: result ? Math.min(40 + result.pressure * 18, 90) : 50,
    },
  ];

  $("matchup-meter").innerHTML = rows
    .map((row) => {
      const leftWidth = `${Math.min(row.leftValue, 100) / 2}%`;
      const rightWidth = `${Math.min(row.rightValue, 100) / 2}%`;
      return `
        <article class="meter-row">
          <header>
            <span>${row.label}</span>
            <span>${row.leftLabel} vs ${row.rightLabel}</span>
          </header>
          <div class="dual-meter">
            <div class="left-fill" style="width:${leftWidth}"></div>
            <div class="right-fill" style="width:${rightWidth}"></div>
            <div class="midline"></div>
          </div>
        </article>
      `;
    })
    .join("");
}

function renderPrediction(result) {
  setText("favorite-team", result.favoriteTeam);
  setText("prediction-lens", `${state.selected.city} | ${state.selected.battingTeam} chase`);
  setText("win-pct", result.favoriteTeam);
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
  setText("poster-caption", `${result.favoriteTeam} look best placed in this ${state.selected.city} chase scenario.`);
  setText("stadium-tagline", `${state.selected.city} match focus`);
  $("win-meter").style.width = `${result.chasingWinPct}%`;
  renderProjection(result.projection);
  renderPressureGraph(result);
  renderPhaseBreakdown(result);
  renderMatchupMeter(result);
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
