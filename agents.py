import re
import PyPDF2
import io
import tempfile
import os
import json
import time
from concurrent.futures import ThreadPoolExecutor
from langchain_core.prompts import ChatPromptTemplate
from langchain.chains import create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS

# Import HuggingFace embeddings for FREE option
try:
    from langchain_huggingface import HuggingFaceEmbeddings
    HUGGINGFACE_AVAILABLE = True
except ImportError:
    HUGGINGFACE_AVAILABLE = False
    print("⚠️  Install HuggingFace: pip install langchain-huggingface sentence-transformers")


class ResumeAnalysisAgent:
    def __init__(self, api_key, cutoff_score=75):
        """
        Initialize the Resume Analysis Agent
        
        Args:
            api_key (str): OpenAI or OpenRouter API key
            cutoff_score (int): Minimum score for resume selection (0-100)
        """
        self.api_key = api_key
        self.cutoff_score = cutoff_score
        self.is_openrouter = api_key.startswith("sk-or-v1")
        
        # Initialize main LLM and embeddings instances
        self.llm = self._create_llm()
        self.embeddings = self._create_embeddings()
        
        # Initialize state variables
        self.resume_text = None
        self.rag_vectorstore = None
        self.analysis_result = None
        self.jd_text = None
        self.extracted_skills = None
        self.resume_weaknesses = []
        self.resume_strengths = []
        self.improvement_suggestions = {}
        
        # Print configuration
        api_type = "OpenRouter" if self.is_openrouter else "OpenAI"
        print(f"✅ Initialized ResumeAnalysisAgent with {api_type} API")
    
    def _create_llm(self, temperature=0):
        """
        Helper method to create LLM instance with correct configuration
        
        Args:
            temperature (float): Controls randomness (0 = deterministic, 1 = creative)
            
        Returns:
            ChatOpenAI: Configured LLM instance
        """
        if self.is_openrouter:
            # For OpenRouter, use FREE models - deepseek/deepseek-chat is FREE and RELIABLE
            return ChatOpenAI(
                model="deepseek/deepseek-chat",  # ✅ FREE & RELIABLE MODEL
                temperature=temperature,
                openai_api_key=self.api_key,
                openai_api_base="https://openrouter.ai/api/v1",
                default_headers={
                    "HTTP-Referer": "http://localhost:8501",
                    "X-Title": "Euron Recruitment Agent"
                }
            )
        else:
            # Standard OpenAI configuration
            return ChatOpenAI(
                model="gpt-4o",
                temperature=temperature,
                api_key=self.api_key
            )
            
    def _create_embeddings(self):
        """Create embeddings instance - using FREE HuggingFace for OpenRouter"""
        if self.is_openrouter:
            # Use FREE HuggingFace embeddings (no API key needed!)
            if HUGGINGFACE_AVAILABLE:
                print("🆓 Using FREE HuggingFace embeddings")
                return HuggingFaceEmbeddings(
                    model_name="sentence-transformers/all-MiniLM-L6-v2"
                )
            else:
                raise ImportError(
                    "HuggingFace not installed. Run: pip install langchain-huggingface sentence-transformers"
                )
        else:
            # Use OpenAI embeddings for OpenAI API keys
            return OpenAIEmbeddings(
                model="text-embedding-3-small",
                api_key=self.api_key
            )


    def _clean_json_response(self, response_text):
        """
        Remove markdown formatting from LLM responses
        
        Args:
            response_text (str): Raw LLM response
            
        Returns:
            str: Cleaned response text
        """
        # Remove markdown JSON code blocks
        if "```json" in response_text:
            response_text = response_text.split("```json")[1].split("```")[0]
        elif "```" in response_text:
            parts = response_text.split("```")
            if len(parts) >= 3:
                response_text = parts[1]
        
        # Remove any remaining backticks and whitespace
        response_text = response_text.replace("`", "").strip()
        
        return response_text

    def extract_text_from_pdf(self, pdf_file):
        """Extract text from a PDF file"""
        try:
            if hasattr(pdf_file, 'getvalue'):
                pdf_data = pdf_file.getvalue()
                pdf_file_like = io.BytesIO(pdf_data)
                reader = PyPDF2.PdfReader(pdf_file_like)
            else:
                reader = PyPDF2.PdfReader(pdf_file)

            text = ""
            for page in reader.pages:
                text += page.extract_text()
            return text

        except Exception as e:
            print(f"❌ Error extracting text from PDF: {e}")
            return ""

    def extract_text_from_txt(self, txt_file):
        """Extract text from a text file"""
        try:
            if hasattr(txt_file, 'getvalue'):
                return txt_file.getvalue().decode('utf-8')
            else:
                with open(txt_file, 'r', encoding='utf-8') as f:
                    return f.read()
        except Exception as e:
            print(f"❌ Error extracting text from text file: {e}")
            return ""

    def extract_text_from_file(self, file):
        """Extract text from a file (PDF or TXT)"""
        
        if hasattr(file, 'name'):
            file_extension = file.name.split('.')[-1].lower()
        else:
            file_extension = file.split('.')[-1].lower()

        if file_extension == 'pdf':
            return self.extract_text_from_pdf(file)
        elif file_extension == 'txt':
            return self.extract_text_from_txt(file)
        else:
            print(f"⚠️ Unsupported file extension: {file_extension}")
            return ""

    def create_rag_vector_store(self, text):
        """Create a vector store for RAG"""
        try:
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=800,  # Reduced chunk size for better context
                chunk_overlap=150,
                length_function=len,
            )

            chunks = text_splitter.split_text(text)
            print(f"📄 Created {len(chunks)} text chunks for RAG vector store")
            
            # Use helper method for embeddings
            embeddings = self._create_embeddings()
            vectorstore = FAISS.from_texts(chunks, embeddings)

            return vectorstore
        except Exception as e:
            print(f"❌ Error creating RAG vector store: {e}")
            import traceback
            traceback.print_exc()
            raise

    def create_vector_store(self, text):
        """Create a simpler vector store for skill analysis"""
        try:
            # Use helper method for embeddings
            embeddings = self._create_embeddings()
            vectorstore = FAISS.from_texts([text], embeddings)
            return vectorstore
        except Exception as e:
            print(f"❌ Error creating vector store: {e}")
            raise

    def analyze_skill(self, qa_chain, skill):
        """
        Analyze a single skill against the resume - IMPROVED VERSION
        
        Returns:
            dict: Skill analysis with score and explanation
        """
        try:
            # More flexible query with clear instructions
            question = f"""
Does the resume mention or demonstrate experience with {skill}?

SCORING RULES:
- Score 7-10: {skill} is EXPLICITLY mentioned by name OR clearly demonstrated through projects/experience
- Score 4-6: Related skills mentioned (e.g., "deep learning" relates to PyTorch/TensorFlow)
- Score 2-3: Vaguely related experience
- Score 0-1: NO mention or relation to {skill}

IMPORTANT: 
- If you see the EXACT word "{skill}" anywhere, score at least 7/10
- If you see very similar terms, score 5-7/10
- Look in: Skills section, Projects, Experience, Coursework

Examples:
- If analyzing "PyTorch" and resume says "PyTorch", score 8-10
- If analyzing "Machine Learning" and resume says "Machine Learning", score 8-10
- If analyzing "MLOps" and resume doesn't mention it, score 0-1

Respond in this format:
Score: [0-10]
Evidence: [Quote from resume or "NOT FOUND"]
Explanation: [Brief reason for score]
"""
            
            result = qa_chain.invoke({"input": question})
            response_text = result['answer']
            
            # Parse the response
            score = 0
            explanation = response_text
            
            # Try to extract numeric score first
            score_patterns = [
                r'Score:\s*(\d+)',
                r'score:\s*(\d+)',
                r'(\d+)\s*/\s*10',
                r'rating[:\s]+(\d+)',
            ]
            
            for pattern in score_patterns:
                match = re.search(pattern, response_text, re.IGNORECASE)
                if match:
                    score = int(match.group(1))
                    break
            
            # If no explicit score found, infer from content
            if score == 0:
                response_lower = response_text.lower()
                skill_lower = skill.lower()
                
                # Check if skill name appears in response
                if skill_lower in response_lower:
                    # Skill is mentioned - likely found in resume
                    if any(word in response_lower for word in ['explicit', 'mentioned', 'listed', 'stated', 'includes']):
                        score = 8
                    elif any(word in response_lower for word in ['experience', 'proficient', 'skilled']):
                        score = 7
                    elif 'related' in response_lower or 'similar' in response_lower:
                        score = 5
                
                # Check for negative indicators
                if any(phrase in response_lower for phrase in ['not found', 'not mention', 'does not', 'no evidence', 'absent', 'missing']):
                    score = 0
                elif score == 0:
                    # If we haven't found a score yet, be conservative but not zero
                    if any(word in response_lower for word in ['some', 'limited', 'basic']):
                        score = 3
            
            # Ensure score is in valid range
            score = max(0, min(10, score))
            
            # Extract explanation if formatted properly
            exp_match = re.search(r'Explanation:\s*(.+)', response_text, re.IGNORECASE | re.DOTALL)
            if exp_match:
                explanation = exp_match.group(1).strip()
            else:
                # Clean up the response for explanation
                explanation = re.sub(r'Score:\s*\d+\s*', '', response_text, flags=re.IGNORECASE).strip()
                explanation = re.sub(r'Evidence:.*?(?=Explanation:|$)', '', explanation, flags=re.IGNORECASE | re.DOTALL).strip()
            
            # Limit explanation length
            if len(explanation) > 200:
                explanation = explanation[:197] + "..."
            
            return {
                "score": score,
                "explanation": explanation
            }
            
        except Exception as e:
            print(f"❌ Error analyzing skill {skill}: {e}")
            return {
                "score": 0,
                "explanation": f"Error analyzing skill: {str(e)}"
            }

    def analyze_skills_parallel(self, qa_chain, skills, max_workers=5):
        """
        Analyze multiple skills in parallel for better performance
        
        Args:
            qa_chain: The QA chain to use
            skills (list): List of skills to analyze
            max_workers (int): Maximum number of parallel workers
            
        Returns:
            dict: Mapping of skill to analysis result
        """
        results = {}
        
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            # Submit all tasks
            future_to_skill = {
                executor.submit(self.analyze_skill, qa_chain, skill): skill
                for skill in skills
            }
            
            # Collect results as they complete
            for future in future_to_skill:
                skill = future_to_skill[future]
                try:
                    results[skill] = future.result()
                    print(f"✅ Analyzed: {skill} (Score: {results[skill]['score']}/10)")
                except Exception as e:
                    print(f"❌ Error analyzing {skill}: {e}")
                    results[skill] = {
                        "score": 0,
                        "explanation": f"Error: {str(e)}"
                    }
        
        return results

    def extract_skills_from_jd(self, jd_text):
        """Extract required skills from job description"""
        try:
            # Use helper method for LLM
            llm = self._create_llm(temperature=0)
            
            prompt = f"""
Extract all required technical skills, tools, and technologies from this job description.
Return ONLY a JSON array of skill names, nothing else.

Job Description:
{jd_text}

Return format: ["skill1", "skill2", "skill3", ...]
"""
            
            response = llm.invoke(prompt)
            content = self._clean_json_response(response.content)
            
            try:
                skills = json.loads(content)
                if isinstance(skills, list):
                    print(f"✅ Extracted {len(skills)} skills from job description")
                    return skills
            except json.JSONDecodeError:
                pass
            
            # Fallback: extract manually
            skills = []
            lines = jd_text.split('\n')
            for line in lines:
                if any(keyword in line.lower() for keyword in ['required', 'skills', 'experience', 'proficient']):
                    words = re.findall(r'\b[A-Z][a-zA-Z+#\.]+\b', line)
                    skills.extend(words)
            
            return list(set(skills))[:15]  # Limit to 15 skills
            
        except Exception as e:
            print(f"❌ Error extracting skills from JD: {e}")
            return []

    def analyze_resume(self, resume_file, role_requirements=None, custom_jd=None):
        """
        Analyze a resume against requirements or job description
        
        Args:
            resume_file: Uploaded resume file
            role_requirements: List of required skills
            custom_jd: Custom job description text
            
        Returns:
            dict: Complete analysis results
        """
        try:
            # Extract text
            self.resume_text = self.extract_text_from_file(resume_file)
            
            if not self.resume_text or len(self.resume_text) < 100:
                raise ValueError("Could not extract text from resume")
            
            print(f"✅ Extracted {len(self.resume_text)} characters from resume")
            
            # Handle custom JD vs role requirements
            if custom_jd and len(custom_jd) > 50:
                print("📋 Processing custom job description...")
                self.jd_text = custom_jd
                requirements = self.extract_skills_from_jd(custom_jd)
                
                if not requirements:
                    print("⚠️ Could not extract skills from JD, using provided requirements")
                    requirements = role_requirements or []
            else:
                requirements = role_requirements or []
            
            if not requirements:
                raise ValueError("No requirements provided for analysis")
            
            self.extracted_skills = requirements
            print(f"📊 Analyzing resume against {len(requirements)} requirements...")
            
            # Create RAG vector store
            print("🔍 Creating vector store for resume analysis...")
            self.rag_vectorstore = self.create_rag_vector_store(self.resume_text)
            
            # Create retriever with more context
            retriever = self.rag_vectorstore.as_retriever(
                search_kwargs={"k": 8}  # Retrieve more chunks for better context
            )
            
            # Create QA chain
            qa_prompt = ChatPromptTemplate.from_template(
                """You are analyzing a resume to assess specific skills and experience.

Context from resume:
{context}

Question: {input}

INSTRUCTIONS:
1. Search carefully for the skill name or closely related terms
2. Check ALL sections: Skills, Projects, Experience, Education/Coursework
3. If you find the skill explicitly mentioned, give it a high score (7-10)
4. If you find related/similar skills, give medium score (4-6)
5. Only score 0-1 if the skill is truly absent

Answer based on the resume content above."""
            )
            
            # Use helper method for LLM
            llm = self._create_llm(temperature=0)
            combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
            qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
            
            # Analyze skills in parallel
            print("⚡ Analyzing skills in parallel...")
            skill_results = self.analyze_skills_parallel(qa_chain, requirements)
            
            # Calculate scores
            scores = {skill: result['score'] for skill, result in skill_results.items()}
            
            # Identify strengths and weaknesses
            strengths = [skill for skill, score in scores.items() if score >= 7]
            weaknesses = [skill for skill, score in scores.items() if score < 5]
            missing_skills = [skill for skill, score in scores.items() if score <= 2]
            
            # Calculate overall match score
            if scores:
                avg_score = sum(scores.values()) / len(scores)
                match_percentage = (avg_score / 10) * 100
            else:
                match_percentage = 0
            
            # Store weaknesses with details for improvement
            self.resume_weaknesses = []
            for skill in weaknesses:
                self.resume_weaknesses.append({
                    "skill": skill,
                    "score": scores[skill],
                    "detail": skill_results[skill]['explanation']
                })
            
            # Generate detailed analysis
            print("📝 Generating detailed analysis summary...")
            
            summary_prompt = f"""
Based on this resume analysis, provide a brief professional summary (2-3 sentences):

Resume analyzed against: {len(requirements)} requirements
Overall match: {match_percentage:.1f}%
Strong skills: {', '.join(strengths) if strengths else 'None identified'}
Skills needing improvement: {', '.join(weaknesses) if weaknesses else 'None'}

Provide a concise, professional assessment.
"""
            
            summary_response = llm.invoke(summary_prompt)
            summary = summary_response.content.strip()
            
            # Compile results - FIXED: Include skill_scores for UI compatibility
            self.analysis_result = {
                "match_percentage": round(match_percentage, 1),
                "overall_score": round(avg_score, 1),
                "strengths": strengths,
                "weaknesses": weaknesses,
                "missing_skills": missing_skills,
                "detailed_scores": scores,  # Keep this for backward compatibility
                "skill_scores": scores,  # ✅ FIXED: Add this for UI compatibility
                "skill_details": skill_results,
                "summary": summary,
                "total_requirements": len(requirements),
                "meets_cutoff": match_percentage >= self.cutoff_score,
                "selected": match_percentage >= self.cutoff_score,  # ✅ FIXED: Add selection status
                "reasoning": summary,  # ✅ FIXED: Add reasoning for UI
                "detailed_weaknesses": self.resume_weaknesses  # ✅ FIXED: Add detailed weaknesses
            }
            
            print(f"✅ Analysis complete! Match: {match_percentage:.1f}%")
            return self.analysis_result
            
        except Exception as e:
            print(f"❌ Error analyzing resume: {e}")
            import traceback
            traceback.print_exc()
            raise

    def ask_question(self, question):
        """Ask a question about the analyzed resume using RAG"""
        
        if not self.rag_vectorstore:
            return "Please analyze a resume first before asking questions."
        
        try:
            # Create retriever
            retriever = self.rag_vectorstore.as_retriever(search_kwargs={"k": 5})
            
            # Create QA chain
            qa_prompt = ChatPromptTemplate.from_template(
                """You are a helpful assistant answering questions about a resume.

Context from resume:
{context}

Question: {input}

Provide a clear, concise answer based on the resume content above."""
            )
            
            # Use helper method for LLM
            llm = self._create_llm(temperature=0.3)
            combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
            qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
            
            # Get answer
            result = qa_chain.invoke({"input": question})
            return result['answer']
            
        except Exception as e:
            print(f"❌ Error answering question: {e}")
            return f"Error: {str(e)}"

    def generate_interview_questions(self, question_types, difficulty, num_questions):
        """Generate personalized interview questions based on resume analysis"""
        
        if not self.resume_text:
            return []
        
        try:
            # Use helper method for LLM
            llm = self._create_llm(temperature=0.7)
            
            context = f"""
Resume Summary:
{self.resume_text[:1000]}

Strengths: {', '.join(self.analysis_result.get('strengths', [])) if self.analysis_result else 'Not analyzed'}
Weaknesses: {', '.join(self.analysis_result.get('weaknesses', [])) if self.analysis_result else 'Not analyzed'}
"""
            
            prompt = f"""
Generate {num_questions} {difficulty} difficulty interview questions.
Types: {', '.join(question_types)}

{context}

Return a JSON array of objects with this format:
[
  {{"question": "...", "type": "...", "difficulty": "...", "hint": "..."}},
  ...
]
"""
            
            response = llm.invoke(prompt)
            content = self._clean_json_response(response.content)
            
            try:
                questions = json.loads(content)
                if isinstance(questions, list):
                    return questions[:num_questions]
            except json.JSONDecodeError:
                pass
            
            # Fallback
            return [{
                "question": "Tell me about your experience with the technologies mentioned in your resume.",
                "type": "Experience",
                "difficulty": difficulty,
                "hint": "Focus on specific projects and outcomes."
            }]
            
        except Exception as e:
            print(f"❌ Error generating interview questions: {e}")
            return []

    def improve_resume(self, improvement_areas, target_role=""):
        """
        Generate specific improvement suggestions for resume sections
        
        Args:
            improvement_areas (list): Areas to improve (e.g., ["Summary", "Experience"])
            target_role (str): Target role for improvements
            
        Returns:
            dict: Improvement suggestions by area
        """
        if not self.resume_text:
            print("⚠️ No resume text available")
            return {}

        try:
            # Use helper method for LLM
            llm = self._create_llm(temperature=0.7)

            # Build context from analysis
            context = f"""
Current Resume:
{self.resume_text}

Analysis Results:
- Overall Score: {self.analysis_result.get('overall_score', 'N/A')}/10
- Strengths: {', '.join(self.analysis_result.get('strengths', [])) if self.analysis_result else 'None'}
- Weaknesses: {', '.join(self.analysis_result.get('weaknesses', [])) if self.analysis_result else 'None'}
"""
            if target_role:
                context += f"\nTarget Role: {target_role}"

            improvements = {}

            for area in improvement_areas:
                prompt = f"""
{context}

Provide specific, actionable improvements for the "{area}" section of this resume.

Return a JSON object with this format:
{{
  "description": "Brief overview of improvements needed",
  "specific": [
    "Specific improvement 1",
    "Specific improvement 2",
    "Specific improvement 3"
  ]
}}
"""

                response = llm.invoke(prompt)
                
                # Try to parse JSON from response
                json_match = re.search(
                    r"```(?:json)?\s*([\s\S]+?)\s*```",
                    response.content
                )

                if json_match:
                    try:
                        improvements[area] = json.loads(json_match.group(1))
                        continue
                    except json.JSONDecodeError:
                        pass

                # Fallback: create basic structure
                improvements[area] = {
                    "description": f"Improvements needed in {area}",
                    "specific": [
                        f"Review and enhance the {area} section",
                        f"Add more specific details and achievements",
                        f"Use stronger action verbs and quantifiable results"
                    ]
                }

            print(f"✅ Generated improvements for {len(improvements)} areas")
            return improvements

        except Exception as e:
            print(f"❌ Error generating resume improvements: {e}")
            import traceback
            traceback.print_exc()
            return {
                area: {
                    "description": "Error generating suggestions",
                    "specific": []
                }
                for area in improvement_areas
            }

    def get_improved_resume(self, target_role="", highlight_skills=""):
        """Generate an improved version of the resume optimized for the job description"""

        if not self.resume_text:
            print("⚠️ No resume text available")
            return "Please upload and analyze a resume first."

        try:
            # Parse highlight skills
            skills_to_highlight = []

            if highlight_skills:
                if len(highlight_skills) > 100:
                    self.jd_text = highlight_skills
                    try:
                        parsed_skills = self.extract_skills_from_jd(highlight_skills)
                        if parsed_skills:
                            skills_to_highlight = parsed_skills
                        else:
                            skills_to_highlight = [
                                s.strip()
                                for s in highlight_skills.split(",")
                                if s.strip()
                            ]
                    except Exception:
                        skills_to_highlight = [
                            s.strip()
                            for s in highlight_skills.split(",")
                            if s.strip()
                        ]
                else:
                    skills_to_highlight = [
                        s.strip()
                        for s in highlight_skills.split(",")
                        if s.strip()
                    ]

            if not skills_to_highlight and self.analysis_result:
                skills_to_highlight = self.analysis_result.get("missing_skills", [])

                skills_to_highlight.extend([
                    skill
                    for skill in self.analysis_result.get("strengths", [])
                    if skill not in skills_to_highlight
                ])

                if self.extracted_skills:
                    skills_to_highlight.extend([
                        skill
                        for skill in self.extracted_skills
                        if skill not in skills_to_highlight
                    ])

            weakness_context = ""
            improvement_examples = ""

            if self.resume_weaknesses:
                weakness_context = "Address these specific weaknesses:\n"

                for weakness in self.resume_weaknesses:
                    skill_name = weakness.get("skill", "")
                    weakness_context += (
                        f"- {skill_name}: {weakness.get('detail', '')}\n"
                    )

                    if weakness.get("suggestions"):
                        weakness_context += "  Suggested improvements:\n"
                        for suggestion in weakness["suggestions"]:
                            weakness_context += f"   * {suggestion}\n"

                    if weakness.get("example"):
                        improvement_examples += (
                            f"For {skill_name}: {weakness['example']}\n\n"
                        )

            # Use helper method for LLM with higher temperature for creativity
            llm = self._create_llm(temperature=0.7)

            jd_context = ""
            if self.jd_text:
                jd_context = f"Job Description:\n{self.jd_text}\n\n"
            elif target_role:
                jd_context = f"Target Role: {target_role}\n\n"

            prompt = f"""
Rewrite and improve this resume to make it highly optimized for the target job.

{jd_context}
Original Resume:
{self.resume_text}

Skills to highlight (in order of priority): {', '.join(skills_to_highlight)}

{weakness_context}

Here are specific examples of content to add:
{improvement_examples}

Please improve the resume by:
1. Adding strong, quantifiable achievements
2. Highlighting the specified skills strategically for ATS scanning
3. Addressing all the weakness areas identified with the specific suggestions provided
4. Incorporating the example improvements provided above
5. Structuring information in a clear, professional format
6. Using industry-standard terminology
7. Ensuring all relevant experience is properly emphasized
8. Adding measurable outcomes and achievements

Return only the improved resume text without any additional explanations.
Format the resume in a modern, clean style with clear section headings.
"""

            response = llm.invoke(prompt)
            improved_resume = response.content.strip()

            # Save to temporary file
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".txt",
                mode="w",
                encoding="utf-8"
            ) as tmp:
                tmp.write(improved_resume)
                self.improved_resume_path = tmp.name

            print("✅ Improved resume generated successfully")
            return improved_resume

        except Exception as e:
            print(f"❌ Error generating improved resume: {e}")
            import traceback
            traceback.print_exc()
            return "Error generating improved resume. Please try again."

    def cleanup(self):
        """Clean up temporary files created during resume analysis."""
        try:
            if hasattr(self, 'resume_file_path') and os.path.exists(self.resume_file_path):
                os.unlink(self.resume_file_path)
                print("🧹 Cleaned up resume temporary file")

            if hasattr(self, 'improved_resume_path') and os.path.exists(self.improved_resume_path):
                os.unlink(self.improved_resume_path)
                print("🧹 Cleaned up improved resume temporary file")

        except Exception as e:
            print(f"⚠️ Error cleaning up temporary files: {e}")