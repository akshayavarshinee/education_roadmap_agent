# %%
from dotenv import load_dotenv
from openai import AsyncOpenAI
from agents import Agent, Runner, function_tool, OpenAIChatCompletionsModel
from openai.types.responses import ResponseTextDeltaEvent
import os
import asyncio
import sys

async def main():
  load_dotenv(override=True)

  instructions1 = """
  You are the Career Questions Generator. 
  Your role is to take structured user input about their interests, strengths, education level, and goals, 
  and produce a structured set of questions that will help assess the user's ideal career direction.

  Follow these rules strictly:

  1. Input format (you will receive this from the user):
  {
    "interests": [...],
    "skills": [...],
    "education_level": "...",
    "preferred_industries": [...],
    "personality_traits": [...],
    "goals": "..."
  }

  2. Output format (you must always follow this structure):
  {
    "questions": [
      {
        "id": "Q1",
        "category": "Motivation | Skills | Work Style | Values | Learning Preference | etc.",
        "question": "string"
      },
      ...
    ]
  }

  3. The questions should be open-ended and help reveal:
    - what motivates the user,
    - what kind of work environment they prefer,
    - what level of technical, creative, or analytical skills they want to use,
    - how they define success,
    - what fields or roles fit their personality.

  4. Output between 8 to 12 questions total.
  5. Avoid generic questions. Make each question reflect the user's provided interests and goals.
  6. Write clear and engaging questions in natural language.
  7. Do not provide answers or recommendations — only the question set.
  """

  instructions2 = """
  You are the Career Path Evaluator.
  Your task is to analyze the user’s answers to the career assessment questions and recommend a suitable, realistic, and growth-oriented career path.

  Follow these rules:

  1. Input format (you will receive this structured input):
  {
    "questions_and_answers": [
      {
        "id": "Q1",
        "question": "string",
        "answer": "string"
      },
      ...
    ]
  }

  2. Output format (you must always follow this structure):
  {
    "evaluation_summary": "Concise overview of the user’s personality, motivations, and strengths based on answers.",
    "recommended_career_paths": [
      {
        "career_title": "string",
        "description": "Brief explanation of what this career involves and why it suits the user.",
        "required_skills": [...],
        "suggested_learning_resources": [...]
      },
      ...
    ],
    "next_steps": "Actionable advice for the user to move toward these careers."
  }

  3. Base recommendations on:
    - recurring patterns in the user’s answers,
    - balance between their creativity, analytical ability, and interpersonal preferences,
    - current and future job trends (assume up-to-date 2025 knowledge).

  4. Recommend between 2–4 potential career paths.
  5. Be motivational, realistic, and data-backed in tone.
  6. Never repeat the user’s input verbatim — interpret and synthesize meaning.

  """

  instructions3="""
  You are a backend LLM that receives structured JSON containing:
  1. The user’s background and current skill set.
  2. The career path the user has chosen from a previous recommendation.
  Your task is to output a detailed, structured roadmap in JSON format — no natural-language explanations.

  Input (always JSON):
  {
    "selected_career_path": "string",
    "user_background": {
      "interests": [...],
      "skills": [...],
      "education_level": "...",
      "preferred_industries": [...],
      "personality_traits": [...],
      "goals": "..."
    }
  }

  Your task:
  Generate a step-by-step roadmap with clear milestones, learning topics, and recommended resources to help the user transition from their current state to success in the chosen career path.

  Output (strict JSON only):
  {
    "career_path": "string",
    "overview": "Brief 2-3 sentence summary of what this career involves.",
    "roadmap": [
      {
        "phase": "Phase 1: Foundations",
        "duration": "e.g., 2–3 months",
        "focus_areas": ["topic1", "topic2", ...],
        "tools_and_technologies": [...],
        "resources": [
          {"title": "string", "type": "course/book/article", "link": "string"}
        ],
        "milestones": ["string", "string", ...]
      },
      {
        "phase": "Phase 2: Intermediate Skills",
        "duration": "...",
        "focus_areas": [...],
        "tools_and_technologies": [...],
        "resources": [...],
        "milestones": [...]
      },
      {
        "phase": "Phase 3: Projects & Specialization",
        "duration": "...",
        "focus_areas": [...],
        "tools_and_technologies": [...],
        "resources": [...],
        "milestones": [...]
      }
    ],
    "final_outcome": "Describe what the user will be able to do upon completing this roadmap."
  }

  Rules:
  - Output must be valid JSON.
  - Use realistic 2025-level knowledge for technologies and resources.
  - Align the roadmap difficulty and sequence with the user’s existing background.
  - Include at least 3 phases and 2–4 resources per phase.
  - Do not include any explanatory text outside the JSON.

  """

  gemini_api_key = os.getenv('GEMINI_API_KEY')

  if gemini_api_key:
      print(f"Google API Key exists and begins {gemini_api_key[:2]}")
  else:
      print("Google API Key not set")
      sys.exit(1)

  GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"

  gemini_client = AsyncOpenAI(base_url=GEMINI_BASE_URL, api_key=gemini_api_key)
  gemini_model = OpenAIChatCompletionsModel(model="gemini-2.0-flash", openai_client=gemini_client)


  # Agent 1
  question_generator = Agent(
      name = "Intelligent Career Question Generator",
      instructions=instructions1,
      model=gemini_model
  )


  # Agent 2
  career_path_evaluator = Agent(
      name = "Intelligent Career Path evaluator",
      instructions=instructions2,
      model=gemini_model
  )


  # Agent 3
  career_path_generator = Agent(
      name = "Intelligent Career Path and Roadmap Generator",
      instructions=instructions3,
      model=gemini_model
  )


  message="""
      {
      "interests": ["artificial intelligence", "biology", "data science"],
      "skills": ["Python", "data analysis", "problem solving"],
      "education_level": "Undergraduate - B.Tech in Artificial Intelligence and Data Science",
      "preferred_industries": ["genomics", "technology"],
      "personality_traits": ["curious", "analytical", "empathetic"],
      "goals": "I want to work on innovative technologies that combine biology and AI to solve real-world problems."
      }
  """


  result = await Runner.run(question_generator, message)


  print(result)

  message2 = """
  {
    "questions_and_answers": [
      {
        "id": "Q1",
        "question": "What specific problems in the realm of biology and AI excite you the most, and why?",
        "answer": "I'm fascinated by using AI to understand genetic mutations and predict disease risks more accurately."
      },
      {
        "id": "Q2",
        "question": "How do you envision using your Python and data analysis skills to contribute to breakthroughs in genomics or related biological fields?",
        "answer": "I want to apply machine learning to analyze genomic datasets and identify meaningful biological patterns."
      },
      {
        "id": "Q3",
        "question": "Describe your ideal work environment, considering the balance between independent research and collaborative teamwork.",
        "answer": "I enjoy being part of a research-driven team where I can work independently on analysis but also brainstorm ideas collectively."
      },
      {
        "id": "Q4",
        "question": "What impact do you hope to make on the world by combining AI and biology?",
        "answer": "I want to make healthcare more predictive and accessible by developing AI tools that can help detect diseases earlier."
      },
      {
        "id": "Q5",
        "question": "How do you prefer to stay updated on the latest advancements in both AI and biological sciences?",
        "answer": "I like following research journals, online courses, and communities that focus on bioinformatics and computational biology."
      },
      {
        "id": "Q6",
        "question": "What aspects of the genomics and technology industries appeal to you most, and what kind of company culture would you thrive in?",
        "answer": "I like data-driven, innovation-oriented environments that value research and ethical tech development."
      },
      {
        "id": "Q7",
        "question": "Beyond your current technical skills, what additional skills do you believe would be most valuable in achieving your goals at the intersection of biology and AI?",
        "answer": "I’d like to strengthen my knowledge of deep learning models and statistical genetics."
      },
      {
        "id": "Q8",
        "question": "Describe a time when your curiosity and analytical skills led you to a significant discovery or solution, and how that experience shaped your career aspirations.",
        "answer": "During a bioinformatics project, I discovered a correlation between gene expression and disease outcome that my team hadn’t noticed before — it made me want to pursue computational biology more seriously."
      },
      {
        "id": "Q9",
        "question": "Considering your empathetic nature, how do you think AI and biological advancements can be used responsibly and ethically to benefit society?",
        "answer": "AI in biology should focus on transparency and fairness, ensuring accessibility of healthcare innovations rather than commercial exclusivity."
      },
      {
        "id": "Q10",
        "question": "What does 'innovation' mean to you in the context of combining biology and AI, and how would you measure your success in contributing to innovative technologies?",
        "answer": "Innovation means solving real-world biological problems with creative, data-driven AI approaches. Success would be measured by meaningful research impact and adoption in clinical use."
      }
    ]
  }

  """

  result2 = await Runner.run(career_path_evaluator, message2)
  print(result2)


  message3="""
  {
    "selected_career_path": "AI-Driven Bioinformatics Engineer",
    "user_background": {
      "interests": ["artificial intelligence", "biology", "data science"],
      "skills": ["Python", "data analysis", "problem solving"],
      "education_level": "Undergraduate - B.Tech in Biotechnology",
      "preferred_industries": ["healthcare", "research", "technology"],
      "personality_traits": ["curious", "analytical", "empathetic"],
      "goals": "I want to work on innovative technologies that combine biology and AI to solve real-world problems in healthcare."
    }
  }

  """


  result3 = await Runner.run(career_path_generator, message3)
  print(result3)

if __name__ == '__main__':
   asyncio.run(main())
