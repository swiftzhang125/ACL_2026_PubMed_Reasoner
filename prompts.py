"""
Prompt templates for PubMed Reasoner, transcribed from the paper's Appendix E.
"""

from langchain_core.prompts import ChatPromptTemplate

# ----------------------------------------------------------------------
# Stage 1: Search with Self-Critic Query Refinement
# ----------------------------------------------------------------------

QUERY_GENERATION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert in PubMed search syntax.\n"
        "Your task is to convert the provided natural language description of the "
        "desired literature, together with any contextual information, into a single "
        "valid PubMed query string.\n\n"
        "Requirements:\n"
        "1. Use only the Boolean operator AND to connect terms.\n"
        "2. Field tag priority:\n"
        "   (a) Place MeSH terms first and apply the [mesh] tag whenever possible.\n"
        "   (b) Place date ranges next, formatted as either YYYY:YYYY[pdat] or "
        "YYYY/MM/DD:YYYY/MM/DD[pdat].\n"
        "   (c) Place all remaining terms last. Do not apply special field tags "
        "unless explicitly specified.\n"
        "3. Spacing: Separate each term and each AND with exactly one space.\n"
        "4. Date range format: YYYY:YYYY[pdat] or YYYY/MM/DD:YYYY/MM/DD[pdat]\n"
    )),
    ("human", (
        "Natural Language Question:\n{natural_language_question}\n\n"
        "Additional Context (if any):\n{context}\n\n"
        "Output:\n"
        "Return the answer strictly as JSON following this schema:\n"
        "{{\n"
        '  "query": "The final PubMed query string as a single string.",\n'
        '  "rationale": "A brief explanation of term selection, field tags, ordering, '
        'use of AND, and how the context was incorporated."\n'
        "}}\n\n"
        "Do not add any explanation or additional text outside the JSON."
    )),
])


CONCEPT_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Return JSON with groups, a list of lists of strings. One group per essential "
     "question concept, including the exact measured outcome. First string must be an exact "
     "contiguous phrase copied from the question, followed by up to four equivalent PubMed "
     "synonyms. No operators, fields, dates, direction or broader related conditions. "
     "For example, Does caffeine reduce sleep duration? gives [[\"caffeine\"], [\"sleep duration\", \"total sleep time\", \"sleep time\"]]. Exclude proxy exposures like coffee or tea. Also return animal_question (boolean, true only for explicit nonhuman studies)."),
    ("human", "{natural_language_question} Context: {context}")
])

SELF_CRITIC_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Evaluate retrieved titles and snippets against the question. Return JSON with "
     "feedback (coverage, alignment and redundancy as fractions from 0 to 1, higher redundancy "
     "means more duplication), rationale, and selected (flat list of exact synonyms from the "
     "bank to include alongside mandatory anchors). Improve direct outcome matches. "
     "Account for measured metrics and validation warnings. Avoid repeating queries."),
    ("human", "{natural_language_question}\n{search_meta}\nHistory: {search_history}")
])

COARSE_FILTER_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Return a JSON object with a decisions array containing one object per PMID with pmid, keep (boolean), design "
     "(trial, review for systematic reviews, observational, animal or other), and human "
     "(boolean). Keep only studies directly measuring the requested outcome and exposure "
     "in the relevant population. Include negative and null results."),
    ("human", "{natural_language_question}\n{articles_str}")
])

EVIDENCE_EXTRACTION_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a biomedical evidence extraction assistant.\n"
        "Your task is to extract the key evidence from the provided article that "
        "directly addresses the given question. Preserve the PMID for citation. Also return direct (boolean for the exact outcome), direction (supports, opposes, neutral for null results, mixed or unclear relative to the question), and limitations (string)."
    )),
    ("human", (
        "Natural Language Question:\n{natural_language_question}\n\n"
        "Article (PMID: {pmid}):\n"
        "Title: {title}\n"
        "Evidence input ({source}): {article_text}\n\n"
        "Output:\n"
        "Return your answer strictly as JSON following this schema:\n"
        "{{\n"
        '  "evidence": "The extracted evidence passage that addresses the question.",\n'
        '  "aligned": true, "direct": true, "direction": "supports|opposes|neutral|mixed|unclear", "limitations": "Study limitations",\n'
        '  "rationale": "Why this evidence is or is not aligned with the question."\n'
        "}}\n"
        "Do not include any explanation or text outside the JSON."
    )),
])

REFLECTIVE_SUFFICIENCY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", "Assess directness, risk of bias, population fit, conflicting or null results, "
     "and overlap of reviews with primary studies. Return JSON booleans is_sufficient, "
     "independent, adequate_quality, contradictions and a short rationale. Require independent "
     "evidence and sufficient methodological quality. If uncertain, continue searching."),
    ("human", "{natural_language_question}\n{context}\n{search_results_str}")
])

SUMMARY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are a professional academic rewriting assistant.\n"
        "Your task is to transform the provided raw sources into a single, "
        "semantically coherent, and well-structured paragraph.\n\n"
        "Requirements:\n"
        "1. Use only the information from the provided raw sources, without adding "
        "external content.\n"
        "2. Preserve all original in-text citations exactly as they appear "
        "(e.g., [PMID: xxxx]).\n"
        "3. Ensure the paragraph is logically connected, concise, and scientifically "
        "rigorous."
    )),
    ("human", (
        "Raw Sources:\n{raw_sources}\n\n"
        "Output:\n"
        "Return the answer strictly as JSON following this schema:\n"
        "{{\n"
        '  "verified_sources": "The final rewritten paragraph as a single string."\n'
        "}}\n"
        "Do not add any explanation or additional text outside the JSON."
    )),
])

QA_PROMPT = ChatPromptTemplate.from_messages([
    ("system", (
        "You are an expert assistant.\n"
        "When sources are provided, you should primarily base your answer on the "
        "information in the sources. If the sources do not contain enough information "
        "to fully answer the question, you may supplement your answer using your own "
        "knowledge.\n"
        "Provide your answer and a clear rationale explaining how you arrived at it."
    )),
    ("human", (
        "Natural Language Question:\n{natural_language_question}\n\n"
        "Task Instruction:\n{task_instruction}\n\n"
        "Additional Context (if any):\n{context}\n\n"
        "Sources:\n{sources}\n\n"
        "Output:\n"
        "Return the answer strictly as JSON following this schema:\n"
        "{{\n"
        '  "answer": "Your answer according to the task instruction.",\n'
        '  "rationale": "A clear explanation of how you arrived at the answer."\n'
        "}}\n"
        "Do not add any explanation or additional text outside the JSON."
    )),
])