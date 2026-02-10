#!/usr/bin/env python3
"""
Diagnostic Script for Resume Analysis Agent
This script tests each component independently to identify issues
"""

import sys
import os

def test_imports():
    """Test if all required packages are installed"""
    print("\n" + "="*60)
    print("TESTING IMPORTS")
    print("="*60)
    
    required_packages = [
        ('streamlit', 'streamlit'),
        ('PyPDF2', 'pypdf2'),
        ('langchain', 'langchain'),
        ('langchain_openai', 'langchain-openai'),
        ('langchain_community', 'langchain-community'),
        ('faiss', 'faiss-cpu'),
    ]
    
    all_imported = True
    
    for module_name, package_name in required_packages:
        try:
            __import__(module_name)
            print(f"✅ {package_name:30s} - Installed")
        except ImportError as e:
            print(f"❌ {package_name:30s} - Missing")
            print(f"   Install with: pip install {package_name}")
            all_imported = False
    
    return all_imported


def test_api_key():
    """Test if API key is configured"""
    print("\n" + "="*60)
    print("TESTING API KEY")
    print("="*60)
    
    # Check environment variable
    api_key = os.environ.get('OPENROUTER_API_KEY') or os.environ.get('OPENAI_API_KEY')
    
    if not api_key:
        print("⚠️  No API key found in environment variables")
        print("   Set with: export OPENROUTER_API_KEY='your-key-here'")
        api_key = input("\n   Enter your API key to test: ").strip()
    
    if not api_key:
        print("❌ No API key provided")
        return None
    
    # Basic validation
    if api_key.startswith("sk-or-v1"):
        print("✅ OpenRouter API key format detected")
        return api_key
    elif api_key.startswith("sk-"):
        print("✅ OpenAI API key format detected")
        return api_key
    else:
        print("⚠️  API key format not recognized")
        print(f"   Key starts with: {api_key[:10]}...")
        return api_key


def test_agent_initialization(api_key):
    """Test agent initialization"""
    print("\n" + "="*60)
    print("TESTING AGENT INITIALIZATION")
    print("="*60)
    
    try:
        from agents import ResumeAnalysisAgent
        
        agent = ResumeAnalysisAgent(api_key=api_key)
        print("✅ Agent initialized successfully")
        
        # Test LLM creation
        llm = agent._create_llm()
        print("✅ LLM instance created")
        
        # Test embeddings creation
        embeddings = agent._create_embeddings()
        print("✅ Embeddings instance created")
        
        return agent
    
    except Exception as e:
        print(f"❌ Agent initialization failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def test_pdf_extraction(agent):
    """Test PDF text extraction"""
    print("\n" + "="*60)
    print("TESTING PDF EXTRACTION")
    print("="*60)
    
    # Look for test PDF
    test_files = [
        'test_resume.pdf',
        'sample_resume.pdf',
        'resume.pdf'
    ]
    
    test_file = None
    for filename in test_files:
        if os.path.exists(filename):
            test_file = filename
            break
    
    if not test_file:
        print("⚠️  No test PDF found")
        print(f"   Looking for: {', '.join(test_files)}")
        test_file = input("\n   Enter path to test PDF (or press Enter to skip): ").strip()
        
        if not test_file:
            print("⏭️  Skipping PDF extraction test")
            return True
    
    try:
        with open(test_file, 'rb') as f:
            text = agent.extract_text_from_pdf(f)
        
        if not text:
            print("❌ No text extracted from PDF")
            return False
        
        print(f"✅ Extracted {len(text)} characters from PDF")
        print(f"\n   First 200 characters:")
        print(f"   {text[:200]}")
        
        return True
    
    except Exception as e:
        print(f"❌ PDF extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_embeddings(agent):
    """Test embeddings generation"""
    print("\n" + "="*60)
    print("TESTING EMBEDDINGS")
    print("="*60)
    
    try:
        test_text = "This is a test sentence to generate embeddings."
        
        embeddings = agent._create_embeddings()
        embedding_vector = embeddings.embed_query(test_text)
        
        print(f"✅ Generated embedding of dimension: {len(embedding_vector)}")
        print(f"   First 5 values: {embedding_vector[:5]}")
        
        return True
    
    except Exception as e:
        print(f"❌ Embeddings generation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_vectorstore(agent):
    """Test vector store creation"""
    print("\n" + "="*60)
    print("TESTING VECTOR STORE")
    print("="*60)
    
    try:
        test_resume = """
        John Doe
        Senior Software Engineer
        
        EXPERIENCE:
        - 5 years of Python development
        - Expert in machine learning and data analysis
        - Proficient in PyTorch and TensorFlow
        - Experience with Docker and Kubernetes
        
        EDUCATION:
        BS in Computer Science
        """
        
        vectorstore = agent.create_rag_vector_store(test_resume)
        
        if vectorstore:
            print("✅ Vector store created successfully")
            
            # Test retrieval
            retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
            docs = retriever.get_relevant_documents("Python experience")
            
            print(f"✅ Retrieved {len(docs)} relevant documents")
            if docs:
                print(f"\n   Most relevant chunk:")
                print(f"   {docs[0].page_content[:150]}")
            
            return True
        else:
            print("❌ Vector store creation returned None")
            return False
    
    except Exception as e:
        print(f"❌ Vector store creation failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_skill_analysis(agent):
    """Test single skill analysis"""
    print("\n" + "="*60)
    print("TESTING SKILL ANALYSIS")
    print("="*60)
    
    try:
        test_resume = """
        John Doe
        Senior Software Engineer
        john.doe@email.com
        
        PROFESSIONAL SUMMARY:
        Experienced Python developer with 8 years of software development.
        Expert in machine learning, data science, and backend development.
        
        TECHNICAL SKILLS:
        - Languages: Python, JavaScript, SQL
        - ML Frameworks: PyTorch, TensorFlow, Scikit-learn
        - Tools: Docker, Kubernetes, Git
        - Cloud: AWS, Google Cloud Platform
        
        EXPERIENCE:
        Senior Software Engineer | Tech Corp | 2020-Present
        - Led development of ML pipeline processing 1M+ records daily
        - Implemented PyTorch models achieving 95% accuracy
        - Built scalable backend services using Python and FastAPI
        
        Software Engineer | StartupCo | 2016-2020
        - Developed data analysis tools using Python and Pandas
        - Created automated testing frameworks
        - Collaborated with data science team on ML projects
        """
        
        # Create vector store
        vectorstore = agent.create_rag_vector_store(test_resume)
        retriever = vectorstore.as_retriever(search_kwargs={"k": 8})
        
        # Create QA chain
        from langchain_core.prompts import ChatPromptTemplate
        from langchain.chains import create_retrieval_chain
        from langchain.chains.combine_documents import create_stuff_documents_chain
        
        qa_prompt = ChatPromptTemplate.from_template(
            """You are analyzing a resume to assess specific skills.

Context from resume:
{context}

Question: {input}

Based ONLY on the resume content provided above, answer the question.
If you cannot find clear evidence, state that explicitly.
Be specific and reference actual content from the resume when possible."""
        )
        
        llm = agent._create_llm(temperature=0)
        combine_docs_chain = create_stuff_documents_chain(llm, qa_prompt)
        qa_chain = create_retrieval_chain(retriever, combine_docs_chain)
        
        # Test multiple skills
        test_skills = ["Python", "PyTorch", "JavaScript", "Ruby", "Machine Learning"]
        
        print("\n   Testing skill analysis on sample resume:")
        print("   " + "-"*50)
        
        all_passed = True
        
        for skill in test_skills:
            result = agent.analyze_skill(qa_chain, skill)
            score = result['score']
            explanation = result['explanation'][:80]
            
            # Check if score is reasonable
            if skill == "Ruby":
                # Ruby is NOT in the resume, should score 0-2
                if score <= 2:
                    status = "✅"
                else:
                    status = "⚠️ "
                    all_passed = False
            elif skill in ["Python", "PyTorch", "Machine Learning"]:
                # These ARE in the resume, should score 5+
                if score >= 5:
                    status = "✅"
                else:
                    status = "⚠️ "
                    all_passed = False
            else:
                status = "ℹ️ "
            
            print(f"   {status} {skill:20s} | Score: {score:2d}/10 | {explanation}")
        
        print("   " + "-"*50)
        
        if all_passed:
            print("\n✅ Skill analysis working correctly!")
            print("   - Skills in resume scored 5+")
            print("   - Skills NOT in resume scored 0-2")
        else:
            print("\n⚠️  Skill analysis may have issues")
            print("   - Check scores above")
            print("   - Python/PyTorch/ML should score 5+")
            print("   - Ruby should score 0-2")
        
        return all_passed
    
    except Exception as e:
        print(f"❌ Skill analysis test failed: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all diagnostic tests"""
    print("\n")
    print("╔" + "="*58 + "╗")
    print("║" + " "*58 + "║")
    print("║" + " Resume Analysis Agent - Diagnostic Tests".center(58) + "║")
    print("║" + " "*58 + "║")
    print("╚" + "="*58 + "╝")
    
    results = {}
    
    # Test 1: Imports
    results['imports'] = test_imports()
    
    if not results['imports']:
        print("\n❌ CRITICAL: Missing required packages")
        print("   Fix imports before continuing")
        return
    
    # Test 2: API Key
    api_key = test_api_key()
    results['api_key'] = api_key is not None
    
    if not results['api_key']:
        print("\n❌ CRITICAL: No API key available")
        print("   Cannot continue without API key")
        return
    
    # Test 3: Agent Initialization
    agent = test_agent_initialization(api_key)
    results['initialization'] = agent is not None
    
    if not results['initialization']:
        print("\n❌ CRITICAL: Agent initialization failed")
        return
    
    # Test 4: PDF Extraction (optional)
    results['pdf_extraction'] = test_pdf_extraction(agent)
    
    # Test 5: Embeddings
    results['embeddings'] = test_embeddings(agent)
    
    # Test 6: Vector Store
    results['vectorstore'] = test_vectorstore(agent)
    
    # Test 7: Skill Analysis
    results['skill_analysis'] = test_skill_analysis(agent)
    
    # Summary
    print("\n" + "="*60)
    print("DIAGNOSTIC SUMMARY")
    print("="*60)
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{status:10s} | {test_name.replace('_', ' ').title()}")
    
    print("="*60)
    
    all_critical_passed = all([
        results.get('imports'),
        results.get('api_key'),
        results.get('initialization'),
        results.get('embeddings'),
        results.get('vectorstore'),
        results.get('skill_analysis')
    ])
    
    if all_critical_passed:
        print("\n✅ All critical tests passed!")
        print("   Your Resume Analysis Agent should work correctly.")
        print("\n   Next steps:")
        print("   1. Replace agents.py with agents_fixed.py")
        print("   2. Run: streamlit run app.py")
        print("   3. Upload a resume and test")
    else:
        print("\n⚠️  Some tests failed")
        print("   Review the errors above and fix issues before running the app")
        print("\n   Common fixes:")
        print("   - Missing packages: pip install -r requirements.txt")
        print("   - API key issues: Check key is valid and has credits")
        print("   - Skill analysis issues: Use agents_fixed.py")


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n⏹️  Diagnostic tests interrupted by user")
    except Exception as e:
        print(f"\n\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()