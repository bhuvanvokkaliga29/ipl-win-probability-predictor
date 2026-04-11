const state = {
  siteData: null,
};

function $(id) {
  return document.getElementById(id);
}

function populateSelect(select, options, value) {
  select.innerHTML = "";
  options.forEach((option) => {
    const el = document.createElement("option");
    el.value = option;
    el.textContent = option;
    if (option === value) {
      el.selected = true;
    }
    select.appendChild(el);
  });
}

function updateBowlingOptions() {
  const battingTeam = $("battingTeam").value;
  const teams = state.siteData.teams.filter((team) => team !== battingTeam);
  const currentBowling = $("bowlingTeam").value;
  populateSelect($("bowlingTeam"), teams, teams.includes(currentBowling) ? currentBowling : teams[0]);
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
  ]);
  const cards = items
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
    );
  $("team-profiles").innerHTML = cards.join("");
}

function renderBattersTable(items) {
  const rows = items
    .map(
      (item) => `
        <tr>
          <td>${item.name}</td>
          <td>${item.runs}</td>
          <td>${Number(item.average).toFixed(2)}</td>
          <td>${Number(item.strikeRate).toFixed(2)}</td>
        </tr>
      `,
    )
    .join("");

  $("batters-table").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>Batter</th>
          <th>Runs</th>
          <th>Average</th>
          <th>Strike Rate</th>
        </tr>
      </thead>
      <tbody>${rows}</tbody>
    </table>
  `;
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

  const pointString = projection
    .map((point) => {
      const x =
        padding +
        ((point.over - xMin) / Math.max(xMax - xMin, 1)) * (width - padding * 2);
      const y =
        height -
        padding -
        ((point.winChance - yMin) / (yMax - yMin)) * (height - padding * 2);
      return `${x},${y}`;
    })
    .join(" ");

  const circles = projection
    .map((point) => {
      const x =
        padding +
        ((point.over - xMin) / Math.max(xMax - xMin, 1)) * (width - padding * 2);
      const y =
        height -
        padding -
        ((point.winChance - yMin) / (yMax - yMin)) * (height - padding * 2);
      return `<circle cx="${x}" cy="${y}" r="4" fill="#ffc247"></circle>`;
    })
    .join("");

  svg.innerHTML = `
    <defs>
      <linearGradient id="lineGradient" x1="0%" x2="100%">
        <stop offset="0%" stop-color="#64d8ff"></stop>
        <stop offset="100%" stop-color="#32d6ab"></stop>
      </linearGradient>
    </defs>
    <rect x="0" y="0" width="${width}" height="${height}" rx="18" fill="rgba(255,255,255,0.02)"></rect>
    <line x1="${padding}" y1="${height - padding}" x2="${width - padding}" y2="${height - padding}" stroke="rgba(255,255,255,0.15)"></line>
    <line x1="${padding}" y1="${padding}" x2="${padding}" y2="${height - padding}" stroke="rgba(255,255,255,0.15)"></line>
    <polyline fill="none" stroke="url(#lineGradient)" stroke-width="4" points="${pointString}"></polyline>
    ${circles}
  `;
}

function setText(id, value) {
  $(id).textContent = value;
}

function renderPrediction(result) {
  setText("favorite-team", result.favoriteTeam);
  setText("win-pct", `${result.chasingWinPct.toFixed(1)}%`);
  setText("runs-left", String(result.runsLeft));
  setText("rrr", result.requiredRunRate.toFixed(2));
  setText("resources", `${result.resourceScore}/100`);
  setText("hero-matchup", `${$("battingTeam").value} vs ${$("bowlingTeam").value}`);
  setText("hero-story", result.story.detail);
  setText("story-headline", result.story.headline);
  setText("story-detail", result.story.detail);
  setText("crr", result.currentRunRate.toFixed(2));
  setText("pressure", result.pressure.toFixed(2));
  setText("projected-score", String(result.projectedFinalScore));
  setText("last-five-need", String(result.lastFiveOversNeed));
  setText("balls-per-boundary", `Boundary rhythm: ${result.ballsPerBoundary || 0} balls per four`);
  $("win-meter").style.width = `${result.chasingWinPct}%`;
  $("story-chip").textContent = "Live";
  renderProjection(result.projection);
}

async function submitPrediction(event) {
  event.preventDefault();
  $("form-error").textContent = "";
  $("predict-button").disabled = true;
  $("predict-button").textContent = "Predicting...";

  try {
    const payload = {
      city: $("city").value,
      battingTeam: $("battingTeam").value,
      bowlingTeam: $("bowlingTeam").value,
      target: Number($("target").value),
      score: Number($("score").value),
      oversCompleted: Number($("oversCompleted").value),
      ballsInOver: Number($("ballsInOver").value),
      wicketsFallen: Number($("wicketsFallen").value),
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
    $("predict-button").textContent = "Predict Match";
  }
}

async function init() {
  const response = await fetch("/site_data.json");
  state.siteData = await response.json();

  populateSelect($("city"), state.siteData.cities, "Bengaluru");
  populateSelect($("battingTeam"), state.siteData.teams, "Mumbai Indians");
  updateBowlingOptions();

  $("historical-window").textContent = `${state.siteData.historicalWindow.from} to ${state.siteData.historicalWindow.to}`;
  renderVenueDirectory(state.siteData.venueDirectory);
  renderTeamProfiles(state.siteData.teamProfiles);
  renderBattersTable(state.siteData.topBatters);

  $("battingTeam").addEventListener("change", updateBowlingOptions);
  $("predict-form").addEventListener("submit", submitPrediction);
  $("predict-form").dispatchEvent(new Event("submit", { cancelable: true, bubbles: true }));
}

init().catch((error) => {
  $("form-error").textContent = `Could not load app data: ${error.message}`;
});
