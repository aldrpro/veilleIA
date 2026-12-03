import html
import json
from datetime import datetime, timedelta

import mistralai.client.models
import mistralai.workflows as workflows
import mistralai.workflows.plugins.mistralai as workflows_mistralai
from pydantic import BaseModel, Field

MODEL = "mistral-large-latest"


class VeilleInput(BaseModel):
    days_back: int = Field(default=7, ge=1, le=90, description="Fenêtre de veille en jours.")
    max_items: int = Field(default=8, ge=1, le=20, description="Nombre maximum de sujets traités.")
    language: str = Field(default="fr", description="Langue du rapport (fr ou en).")
    focus: str = Field(default="", description="Thématiques prioritaires optionnelles (ex: LLM, agents, multimodal).")


class NewsCandidate(BaseModel):
    title: str
    summary: str
    category: str
    source_name: str
    source_url: str
    published_hint: str


class CandidateList(BaseModel):
    items: list[NewsCandidate]


class VerifiedItem(BaseModel):
    title: str
    summary: str
    category: str
    press_source_name: str
    press_source_url: str
    original_source_url: str
    original_source_type: str = Field(description="preprint | journal | code_release | blog_lab | other")
    authors: str = ""
    venue: str = ""


class AnalyzedItem(BaseModel):
    title: str
    summary: str
    category: str
    press_source_name: str
    press_source_url: str
    original_source_url: str
    original_source_type: str
    scientific_quality: float = Field(ge=0, le=10)
    buzz_level: float = Field(ge=0, le=10)
    credibility: float = Field(ge=0, le=10)
    importance: float = Field(ge=0, le=10)
    quality_vs_buzz: float
    limitations: list[str]
    takeaway: str


class VeilleOutput(BaseModel):
    generated_at: str
    period_start: str
    period_days: int
    html_report: str
    items: list[AnalyzedItem]


async def _run_agent_json(agent: workflows_mistralai.Agent, prompt: str, model: type[BaseModel]):
    outputs = await workflows_mistralai.Runner.run(
        agent=agent,
        inputs=prompt,
        session=workflows_mistralai.RemoteSession(),
        max_turns=25,
    )
    text = "\n".join(
        output.text for output in outputs if isinstance(output, mistralai.client.models.TextChunk)
    )
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise workflows.WorkflowError(f"L'agent {agent.name} n'a pas renvoyé de JSON exploitable.")
    return model.model_validate_json(text[start : end + 1])


def _research_agent(name: str, instructions: str) -> workflows_mistralai.Agent:
    return workflows_mistralai.Agent(
        model=MODEL,
        name=name,
        description=name,
        instructions=instructions,
        tools=[mistralai.client.models.WebSearchTool()],
    )


COLLECT_INSTRUCTIONS = """Tu es un veilleur scientifique spécialisé en intelligence artificielle.
Ta mission : identifier les actualités IA les plus marquantes publiées depuis {since} (inclus).

Sources à interroger systématiquement avec l'outil de recherche web :
- Google / Google News (recherches ciblées "IA" + date récente)
- arXiv : https://arxiv.org et les flux récents (cs.LG, cs.CL, cs.CV, cs.AI)
- Blogs des grands laboratoires : openai.com/blog, anthropic.com/news, deepmind.google/discover/blog, ai.meta.com/blog, mistral.ai/news, research.google/blog
- Forums spécialisés : reddit.com/r/MachineLearning, reddit.com/r/LocalLLaMA, news.ycombinator.com (Hacker News)

Règles :
- Ne retiens que des sujets soutenus par une annonce concrète (papier, modèle, release, article de blog de labo).
- Pour chaque sujet : titre, résumé en 2-3 phrases, catégorie (modèle / papier / outil / annonce / controverse), média qui en parle, URL, date approximative.
- Classe par pertinence décroissante, maximum {max_items} sujets.
- Réponds UNIQUEMENT avec un objet JSON valide de la forme :
{{"items": [{{"title": "...", "summary": "...", "category": "...", "source_name": "...", "source_url": "...", "published_hint": "..."}}]}}
"""

VERIFY_INSTRUCTIONS = """Tu es un fact-checker scientifique. Pour l'actualité donnée, retrouve la SOURCE ORIGINALE,
de préférence un article scientifique (preprint arXiv, revue à comité de lecture) ou à défaut
la release officielle (code, blog du labo).

- Utilise l'outil de recherche web pour trouver le papier/la release originale ; privilégie arxiv.org, les sites des labos, les dépôts GitHub officiels.
- Ne te contente pas de la reprise presse.
- Réponds UNIQUEMENT avec un objet JSON valide de la forme :
{{"title": "...", "summary": "...", "category": "...", "press_source_name": "...", "press_source_url": "...", "original_source_url": "...", "original_source_type": "preprint|journal|code_release|blog_lab|other", "authors": "...", "venue": "..."}}
"""

ANALYZE_INSTRUCTIONS = """Tu es un analyste critique de l'actualité scientifique en IA. On te fournit une actualité
avec sa source originale. Analyse la source originale (via l'outil de recherche web pour en
retrouver le contenu : abstract, méthodologie, expériences, limites déclarées).

Évalue sur une échelle de 0 à 10 :
- scientific_quality : rigueur méthodologique, taille des expériences, nouveauté scientifique réelle
- buzz_level : ampleur de la couverture médiatique / viralité (10 = battage maximal)
- credibility : crédibilité de la source (revue à comité de lecture > preprint > blog > rumeur)
- importance : intérêt réel pour un chercheur/praticien, en tenant compte du ratio qualité vs buzz

Le champ quality_vs_buzz est le ratio scientific_quality / (buzz_level + 1), arrondi à 2 décimales :
une news à fort ratio a de la substance au-delà du bruit médiatique.

Liste aussi les LIMITES explicites : préprint non relu, expériences manquantes, benchmarks limités,
résultats non reproductibles, annonce sans code, etc.
Termine par un takeaway d'une phrase.

Réponds UNIQUEMENT avec un objet JSON valide de la forme :
{{"title": "...", "summary": "...", "category": "...", "press_source_name": "...", "press_source_url": "...", "original_source_url": "...", "original_source_type": "...", "scientific_quality": 0.0, "buzz_level": 0.0, "credibility": 0.0, "importance": 0.0, "quality_vs_buzz": 0.0, "limitations": ["..."], "takeaway": "..."}}
"""


@workflows.activity(start_to_close_timeout=timedelta(minutes=10))
async def collect_candidates(since: str, max_items: int, focus: str, language: str) -> CandidateList:
    prompt = COLLECT_INSTRUCTIONS.format(since=since, max_items=max_items)
    if focus:
        prompt += f"\nThématiques prioritaires : {focus}."
    prompt += f"\nRédige le rapport en {language}."
    agent = _research_agent("veille-ia-collecteur", prompt)
    return await _run_agent_json(agent, f"Veille IA depuis le {since}. Langue : {language}.", CandidateList)


@workflows.activity(start_to_close_timeout=timedelta(minutes=10))
async def verify_source(candidate: NewsCandidate, language: str) -> VerifiedItem:
    prompt = f"Actualité à vérifier :\n{json.dumps(candidate.model_dump(), ensure_ascii=False, indent=2)}\nLangue : {language}."
    agent = _research_agent("veille-ia-verificateur", VERIFY_INSTRUCTIONS)
    return await _run_agent_json(agent, prompt, VerifiedItem)


@workflows.activity(start_to_close_timeout=timedelta(minutes=10))
async def analyze_item(verified: VerifiedItem, language: str) -> AnalyzedItem:
    prompt = f"Actualité avec source originale :\n{json.dumps(verified.model_dump(), ensure_ascii=False, indent=2)}\nLangue : {language}."
    agent = _research_agent("veille-ia-analyste", ANALYZE_INSTRUCTIONS)
    return await _run_agent_json(agent, prompt, AnalyzedItem)


def _badge(value: float, label: str) -> str:
    color = "#2e7d32" if value >= 7 else "#ef6c00" if value >= 4 else "#c62828"
    return f'<span class="badge" style="border-color:{color};color:{color}">{label} : {value:.1f}/10</span>'


def render_html_report(items: list[AnalyzedItem], generated_at: datetime, since: datetime) -> str:
    tiles = []
    for item in items:
        esc = html.escape
        limitations = "".join(f"<li>{esc(lim)}</li>" for lim in item.limitations) or "<li>Aucune limite majeure identifiée.</li>"
        tiles.append(
            f"""
      <article class="tile">
        <div class="tile-head">
          <span class="category">{esc(item.category)}</span>
          <span class="score">{esc(f"Importance : {item.importance:.1f}/10")}</span>
        </div>
        <h2>{esc(item.title)}</h2>
        <p class="summary">{esc(item.summary)}</p>
        <div class="badges">
          {_badge(item.scientific_quality, "Qualité scientifique")}
          {_badge(item.buzz_level, "Buzz")}
          {_badge(item.credibility, "Crédibilité")}
          <span class="badge ratio">Ratio qualité/buzz : {item.quality_vs_buzz:.2f}</span>
        </div>
        <p class="takeaway"><strong>À retenir :</strong> {esc(item.takeaway)}</p>
        <details>
          <summary>Limites et mises en garde</summary>
          <ul>{limitations}</ul>
        </details>
        <p class="links">
          <a href="{esc(item.original_source_url, quote=True)}">Source originale ({esc(item.original_source_type)})</a>
          · <a href="{esc(item.press_source_url, quote=True)}">Reprise presse ({esc(item.press_source_name)})</a>
        </p>
      </article>"""
        )
    return f"""<!DOCTYPE html>
<html lang="fr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Veille IA — {generated_at:%Y-%m-%d}</title>
<style>
  :root {{ color-scheme: light; }}
  body {{ font-family: -apple-system, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; margin: 0; background: #f4f5f7; color: #1c1e21; }}
  header {{ background: #14213d; color: #fff; padding: 2rem 1.5rem; }}
  header h1 {{ margin: 0 0 .4rem; font-size: 1.5rem; }}
  header p {{ margin: 0; opacity: .8; }}
  main {{ max-width: 1100px; margin: 0 auto; padding: 1.5rem; display: grid; grid-template-columns: repeat(auto-fill, minmax(320px, 1fr)); gap: 1rem; }}
  .tile {{ background: #fff; border-radius: 12px; padding: 1.1rem 1.2rem; box-shadow: 0 1px 4px rgba(0,0,0,.08); display: flex; flex-direction: column; gap: .6rem; }}
  .tile-head {{ display: flex; justify-content: space-between; align-items: center; font-size: .8rem; }}
  .category {{ background: #e3e9f7; color: #14213d; border-radius: 999px; padding: .15rem .6rem; text-transform: uppercase; letter-spacing: .04em; }}
  .score {{ font-weight: 600; }}
  .tile h2 {{ font-size: 1.05rem; margin: 0; }}
  .summary {{ margin: 0; font-size: .92rem; line-height: 1.45; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: .35rem; }}
  .badge {{ border: 1px solid; border-radius: 999px; padding: .12rem .55rem; font-size: .75rem; background: #fff; }}
  .badge.ratio {{ border-color: #14213d; color: #14213d; }}
  .takeaway {{ margin: 0; font-size: .88rem; background: #f0f7f0; border-left: 3px solid #2e7d32; padding: .45rem .6rem; border-radius: 0 6px 6px 0; }}
  details {{ font-size: .85rem; }}
  summary {{ cursor: pointer; font-weight: 600; }}
  details ul {{ margin: .4rem 0 0; padding-left: 1.1rem; }}
  .links {{ margin: auto 0 0; font-size: .8rem; }}
  .links a {{ color: #1a56db; word-break: break-all; }}
</style>
</head>
<body>
<header>
  <h1>Veille scientifique — Intelligence artificielle</h1>
  <p>Générée le {generated_at:%d/%m/%Y à %H:%M} · Période couverte : depuis le {since:%d/%m/%Y} ({(generated_at - since).days} jours) · {len(items)} sujets</p>
</header>
<main>
{''.join(tiles)}
</main>
</body>
</html>"""


@workflows.workflow.define(name="veille-ia")
class VeilleIAWorkflow:
    @workflows.workflow.entrypoint
    async def run(self, input: VeilleInput) -> VeilleOutput:
        now = workflows.workflow.now()
        since = now - timedelta(days=input.days_back)
        since_str = since.strftime("%Y-%m-%d")

        candidates = await collect_candidates(since_str, input.max_items, input.focus, input.language)

        analyzed: list[AnalyzedItem] = []
        for candidate in candidates.items[: input.max_items]:
            verified = await verify_source(candidate, input.language)
            analyzed.append(await analyze_item(verified, input.language))

        analyzed.sort(key=lambda item: item.importance, reverse=True)
        html_report = render_html_report(analyzed, now, since)
        return VeilleOutput(
            generated_at=now.isoformat(),
            period_start=since_str,
            period_days=input.days_back,
            html_report=html_report,
            items=analyzed,
        )
