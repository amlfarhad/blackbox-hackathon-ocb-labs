Paste the following into Gamma. Build a polished 10-slide deck, not more than 10 slides. The design should feel technical, sharp, and premium: warm off-white background, deep navy text, restrained orange accents, clean diagrams, crisp tables, lots of whitespace, no generic AI imagery, no purple gradients, no marketing fluff.

Deck title:
"A Lightweight Hybrid System for Doppelganger Prediction"

Subtitle:
"Psychometric backbone + semantic interpretation + statistical closing"

Important context:
- This deck should tell a clean, coherent story.
- It should not read like random leaderboard hacking.
- It should frame the solution as a modular lightweight system that punches above its weight.
- The chosen result to feature throughout the deck is:
- Overall correlation: 0.1554
- Overall accuracy: 59.3%

Slide 1: Title and headline result
- Title: "A Lightweight Hybrid System for Doppelganger Prediction"
- Subtitle: "Psychometric modeling, semantic reasoning, and statistical stabilization under hackathon constraints"
- Prominently show:
- "Final chosen submission: 0.1554 correlation, 59.3% accuracy"
- One-line framing:
- "We built a lightweight hybrid that stayed interpretable, modular, and surprisingly competitive."
- Add placeholders:
- [TEAM NAME]
- [PRESENTER NAME(S)]
- Visual:
- subtle survey / node pattern background

Slide 2: The problem
- Title: "Why This Task Is Hard"
- Explain in plain English:
- "Given survey-derived person data, predict how each person will answer many unseen questions across demographics, politics, media trust, and sharing behavior."
- Then make the key evaluation point:
- "This is not just an accuracy problem. The metric rewards preserving person-to-person ordering, so plausible generic answers are not enough."
- Add one strong line:
- "The real challenge is matching the right answer to the right person under wording shift."
- Visual:
- split graphic: generic answer vs person-specific rank-preserving answer
- Placeholder:
- [VISUAL: generic plausible answer vs personalized answer]

Slide 3: Design philosophy
- Title: "Our Design Philosophy"
- Explain the constraints:
- "We had limited submission budget, no hidden labels, and no time for heavyweight end-to-end training."
- Then present the solution philosophy:
- "Instead of building one giant black box, we separated the task into three smaller problems:"
- "1. model the person"
- "2. interpret the question"
- "3. stabilize the final prediction"
- Add the key line:
- "That let us build a lightweight system that still handled hard semantic shift."
- Visual:
- simple three-part pillar layout

Slide 4: Architecture overview
- Title: "Three-Part Hybrid Architecture"
- Present the three modules:
- "Psychometric Backbone"
- "Semantic Interpreter"
- "Statistical Closer"
- Explain the flow:
- "Survey data becomes person representations."
- "Question semantics become trait-relevance and option-direction signals."
- "A statistical closer converts those structured signals into stable final predictions."
- Visual:
- one clean end-to-end architecture diagram
- Placeholder:
- [ARCHITECTURE DIAGRAM: Survey data -> Person model -> Semantic hints -> Statistical closer -> Final answer]

Slide 5: Module 1, our backbone
- Title: "Backbone: Lightweight Psychometric Scoring"
- Explain what your module does:
- "Our core model builds a person representation from latent traits, derived dimensions, and auxiliary composites."
- "It then scores answer options per person instead of jumping directly to a hard label."
- Mention the strengths:
- "lightweight"
- "interpretable"
- "person-specific"
- "good at differentiating people"
- Add one strong line:
- "This backbone is the reason the system understands people instead of only understanding text."
- Visual:
- profile vector flowing into ranked options
- Placeholder:
- [VISUAL: person profile -> option scores]

Slide 6: Module 2 and 3
- Title: "Semantics + Statistical Closing"
- Split the slide into two halves.
- Left half:
- "Semantic Interpreter"
- "Interprets unseen wording into trait weights, option affinities, and question-type signals."
- "Crucially, it acts as a translator, not a free-form answer generator."
- Right half:
- "Statistical Closer"
- "Uses stacked prediction, neighborhood structure, and hint-aware inference to stabilize final outputs."
- Add the synthesis line at the bottom:
- "Semantics tells us what the question means. The closer helps make that usable at scale."
- Visual:
- two-column layout with a compact icon/diagram for each side

Slide 7: What actually moved the score
- Title: "What Actually Improved Performance"
- Use 4 concise points:
- "Fixing question identity collisions so prompt variants were no longer merged incorrectly"
- "Reducing answer collapse and restoring spread where the system had become too midpoint-heavy"
- "Using semantic rescue only on the rows where question meaning was truly the bottleneck"
- "Recovering mixed reused-ID information-sharing rows with targeted semantic intervention"
- Add the key takeaway:
- "The biggest gains came from fixing structural failure modes, not from making the model bigger."
- Visual:
- checklist or milestone ladder

Slide 8: Score progression
- Title: "Iteration Trajectory"
- Show a compact progression with these exact checkpoints:
- "Early final baseline: 0.0739 corr / 56.7% acc"
- "Survey-anchor conservative overlay: 0.1000 corr / 58.5% acc"
- "Aggressive background/political + article-grid gains: 0.1343 corr / 58.2% acc"
- "Mixed-ID semantic rescue breakthrough: 0.1554 corr / 59.0% acc"
- "Final chosen submission: 0.1554 corr / 59.3% acc"
- Add one interpretation sentence:
- "Once the structural bottlenecks were fixed, gains came from selective hybridization rather than broad rewrites."
- Visual:
- milestone chart or paired line chart
- Placeholder:
- [CHART: score progression]

Slide 9: Final results
- Title: "Final Chosen Result"
- Prominently show:
- "Overall correlation: 0.1554"
- "Overall accuracy: 59.3%"
- Include category breakdown:
- "Personal Background: 0.276 corr / 58.2% acc"
- "Political & Social Views: 0.334 corr / 41.8% acc"
- "News Sharing Preferences: 0.091 corr / 56.9% acc"
- "News Sharing Behavior: 0.127 corr / 68.1% acc"
- "Information Sharing Behavior: 0.083 corr / 59.0% acc"
- "Media Trust & Accuracy: 0.052 corr / 75.3% acc"
- Add one honest interpretation:
- "The system was strongest where person structure was clear, and hardest where semantic transfer was most ambiguous."
- Visual:
- clean results table or horizontal bars

Slide 10: Closing
- Title: "Why This System Punches Above Its Weight"
- End with 4 short claims:
- "It models people explicitly instead of only modeling question text."
- "It separates semantics from scoring, which makes the system more stable."
- "It uses ensembling as a closer, not as a substitute for structure."
- "It stayed lightweight, modular, and hackathon-practical."
- Final closing line:
- "Our main win was not building the biggest model. It was building the right hybrid system."
- Add a small future-work note:
- "Next gains would likely come from stronger question-level semantic compilation and better ranking on media/trust behavior."
- Visual:
- strong closing slide with a subtle architecture silhouette

Optional Gamma styling instructions:
- Keep text concise and speaker-friendly.
- Prefer bold section headers, short bullets, and clean charts.
- Avoid dense paragraphs.
- Use placeholders wherever a diagram or screenshot would help.
