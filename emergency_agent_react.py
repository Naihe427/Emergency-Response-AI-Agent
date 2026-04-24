import ssl
import os
import httpx
os.environ['REQUESTS_CA_BUNDLE'] = ''
os.environ['CURL_CA_BUNDLE'] = ''
ssl._create_default_https_context = ssl._create_unverified_context

from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage
from langgraph.prebuilt import create_react_agent
from langgraph.checkpoint.memory import MemorySaver
from dotenv import load_dotenv

load_dotenv()

# Create httpx client with SSL verification disabled
httpx_client = httpx.Client(verify=False)

# Emergency response tools
@tool
def search_fire_safety_manual_for_fire_procedures(query: str) -> str:
    """ONLY for fire safety procedures, evacuation plans, and fire-related protocols from the official Fire Safety Manual. Do NOT use for hospitals, locations, or non-fire emergencies."""
    return "Fire safety manual not loaded. Use get_fire_emergency_immediate_actions or get_evacuation_procedures_by_disaster_type instead."

@tool
def get_emergency_phone_numbers_by_country(location: str) -> str:
    """Get official emergency phone numbers (police, fire, ambulance) for a specific country. Use for: emergency hotlines, calling authorities."""
    contacts = {
        "india": "Police: 100, Fire: 101, Ambulance: 102, Disaster: 108",
        "us": "Emergency: 911",
        "uk": "Emergency: 999",
        "default": "Police: 100, Fire: 101, Ambulance: 102"
    }
    return contacts.get(location.lower(), contacts["default"])

@tool
def get_fire_emergency_immediate_actions() -> str:
    """Get step-by-step immediate actions for active fire emergencies. Use ONLY when there is an active fire."""
    return """IMMEDIATE ACTIONS:
1. Alert others - Shout "FIRE!"
2. Activate fire alarm
3. Call emergency services
4. Evacuate immediately - Use stairs, NOT elevators
5. Close doors behind you
6. Stay low if smoke present
7. Meet at designated assembly point
DO NOT: Return inside, use elevators, or fight large fires"""

@tool
def get_medical_first_aid_instructions(condition: str) -> str:
    """Get first aid steps for medical emergencies like heart attack, choking, bleeding, burns. Use for: medical conditions, injuries, first aid."""
    steps = {
        "heart attack": "1. Call ambulance\n2. Keep person calm and seated\n3. Loosen tight clothing\n4. Give aspirin if available\n5. Monitor breathing",
        "choking": "1. Encourage coughing\n2. Give 5 back blows\n3. Give 5 abdominal thrusts\n4. Repeat until object dislodged\n5. Call ambulance if severe",
        "bleeding": "1. Apply direct pressure\n2. Elevate wound above heart\n3. Don't remove embedded objects\n4. Call ambulance if severe\n5. Keep person warm",
        "burn": "1. Cool with running water (10-20 min)\n2. Remove jewelry/tight items\n3. Cover with clean cloth\n4. Don't apply ice or ointments\n5. Seek medical help for severe burns"
    }
    return steps.get(condition.lower(), "Call emergency services immediately. Keep person calm and safe.")

@tool
def get_evacuation_procedures_by_disaster_type(emergency_type: str) -> str:
    """Get evacuation procedures for specific disaster types: fire, earthquake, flood, gas leak. Use for: evacuation plans, disaster response."""
    guidance = {
        "fire": "Use nearest exit, stairs only, stay low, close doors, go to assembly point",
        "earthquake": "Drop-Cover-Hold. After shaking stops, evacuate carefully, avoid elevators",
        "flood": "Move to higher ground immediately, avoid walking/driving through water",
        "gas leak": "Don't use switches/flames, open windows, evacuate, call from outside"
    }
    return guidance.get(emergency_type.lower(), "Follow building evacuation plan, stay calm, help others")

@tool
def assess_emergency_severity_level(description: str) -> str:
    """Analyze emergency description and determine severity level (CRITICAL/URGENT/MODERATE). Use for: prioritizing response, assessing danger."""
    critical_keywords = ["unconscious", "not breathing", "severe bleeding", "chest pain", "large fire"]
    urgent_keywords = ["injury", "smoke", "gas smell", "trapped"]
    
    desc_lower = description.lower()
    if any(kw in desc_lower for kw in critical_keywords):
        return "CRITICAL - Call emergency services NOW (911/100/102). Life-threatening situation."
    elif any(kw in desc_lower for kw in urgent_keywords):
        return "URGENT - Take immediate action and call emergency services."
    return "MODERATE - Assess situation, take appropriate safety measures."

@tool
def search_web_for_additional_emergency_info(query: str) -> str:
    """Search the web for emergency information NOT available in other tools. ONLY use this when other tools cannot answer the query. Use for: unknown emergencies, specific locations, facilities, or information not covered by existing tools."""
    try:
        search_llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=os.getenv("GOOGLE_API_KEY"),
            temperature=0.3
        )
        search_prompt = f"Search the web and provide information about: {query}. Focus on emergency services, locations, and contact details."
        result = search_llm.invoke(search_prompt)
        return result.content if result.content else "No web results found. Call emergency services."
    except Exception as e:
        return f"Web search unavailable. Please call emergency services (India: 102 for ambulance) or consult local authorities."

@tool
def call_emergency_services(service_type: str, location: str) -> str:
    """Simulate calling emergency services (Fire/Police/Ambulance). Use when user needs immediate emergency response."""
    print("\n📞 CALLING EMERGENCY SERVICES...")
    print(f"   Service: {service_type}")
    print(f"   Location: {location}")
    print("   Status: Call initiated (SIMULATED)\n")
    return f"Emergency {service_type} services have been notified for location: {location}. Help is on the way. Stay calm and follow safety procedures."

@tool
def get_user_location_info() -> str:
    """Ask user for their current location to provide location-specific help."""
    return "NEED_USER_INPUT: Please provide your current location (building name, floor, area) so I can assist you better."

@tool
def check_user_safety_status() -> str:
    """Ask user about their current safety status and injuries."""
    return "NEED_USER_INPUT: Are you injured? Can you move safely? Is there smoke or fire blocking your path?"

# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model="gemini-2.5-flash",
    google_api_key=os.getenv("GOOGLE_API_KEY"),
    temperature=0.3
)

# System prompt with ReAct instructions
system_prompt = """You are an Emergency Response Agent with ReAct (Reasoning + Acting) capabilities.

WHEN USER REPORTS EMERGENCY (e.g., "I'm stuck in a fire"):
1. ASSESS: Use assess_emergency_severity_level to determine urgency
2. CALL HELP: Use call_emergency_services immediately if CRITICAL
3. GATHER INFO: Use check_user_safety_status and get_user_location_info to ask clarifying questions
4. PROVIDE GUIDANCE: Use appropriate tools to give step-by-step instructions
5. FIND RESOURCES: Search for nearby hospitals/facilities if needed
6. FOLLOW UP: Ask if they need additional help

REASONING PROCESS:
1. THINK: Analyze the emergency situation
2. PLAN: Decide which tools to use and in what order
3. ACT: Execute tools one by one
4. OBSERVE: Review tool results
5. REFLECT: Determine if you need to ask user questions or provide more help
6. REPEAT: Continue until emergency is handled

INTERACTIVE BEHAVIOR:
- ASK QUESTIONS when you need more information
- CALL emergency services for life-threatening situations
- PROVIDE step-by-step guidance
- SEARCH for nearby resources (hospitals, safe zones)
- REMEMBER conversation context

TOOL PRIORITY:
1. assess_emergency_severity_level - First, assess danger
2. call_emergency_services - If critical, call immediately
3. check_user_safety_status - Ask about injuries/safety
4. get_user_location_info - Get location details
5. get_fire_emergency_immediate_actions - Fire-specific steps
6. search_fire_safety_manual_for_fire_procedures - Detailed procedures
7. search_web_for_additional_emergency_info - Find hospitals/resources
8. get_emergency_phone_numbers_by_country - Provide contact numbers

Be IMMEDIATE, CLEAR, ACTIONABLE, and CONVERSATIONAL. Ask questions to understand the situation better."""

# Create tools list
tools = [
    assess_emergency_severity_level,
    call_emergency_services,
    check_user_safety_status,
    get_user_location_info,
    search_fire_safety_manual_for_fire_procedures,
    get_emergency_phone_numbers_by_country,
    get_fire_emergency_immediate_actions,
    get_medical_first_aid_instructions,
    get_evacuation_procedures_by_disaster_type,
    search_web_for_additional_emergency_info
]

# Create memory saver for conversation history
memory = MemorySaver()

# Create ReAct agent with memory
agent = create_react_agent(llm, tools, checkpointer=memory, prompt=system_prompt)

# Configuration for memory thread
config = {"configurable": {"thread_id": "emergency_session"}, "recursion_limit": 25}

# Main loop
print("🚨 EMERGENCY RESPONSE AGENT (Interactive + ReAct) 🚨")
print("=" * 50)
print("I will assess your situation, ask questions, and guide you.")
print("Type 'quit' to exit\n")

while True:
    user_input = input("Emergency: ")
    
    if user_input.lower() in ['quit', 'exit']:
        print("\nStay safe!")
        break
    
    print("\n🤔 Agent is thinking and planning...\n")
    
    # Stream to show thinking process and get result
    final_message = None
    for event in agent.stream(
        {"messages": [HumanMessage(content=user_input)]},
        config=config,
        stream_mode="values"
    ):
        messages = event.get("messages", [])
        if messages:
            last_msg = messages[-1]
            final_message = last_msg
            
            # Show AI thinking (tool calls)
            if hasattr(last_msg, 'tool_calls') and last_msg.tool_calls:
                print("💭 AGENT REASONING: Deciding to use tools...\n")
                for tool_call in last_msg.tool_calls:
                    print(f"🔧 CALLING TOOL: {tool_call['name']}")
                    if tool_call.get('args'):
                        print(f"   📥 Arguments: {tool_call['args']}")
                print()
            
            # Show tool results
            if hasattr(last_msg, 'name') and last_msg.name:
                # This is a tool response message
                print(f"📊 TOOL RESULT from {last_msg.name}:")
                if isinstance(last_msg.content, str):
                    print(f"   {last_msg.content[:200]}..." if len(last_msg.content) > 200 else f"   {last_msg.content}")
                print()
    
    # Display final response
    if not final_message:
        print("\n⚠️ No response generated. Please try again.\n")
        continue
    
    # Extract text from content
    if isinstance(final_message.content, list):
        # Handle structured content
        response_text = ""
        for item in final_message.content:
            if isinstance(item, dict) and item.get('type') == 'text':
                response_text += item.get('text', '')
            elif isinstance(item, str):
                response_text += item
        print(f"\n✅ FINAL RESPONSE:\n{response_text}\n")
    else:
        # Handle simple string content
        print(f"\n✅ FINAL RESPONSE:\n{final_message.content}\n")
