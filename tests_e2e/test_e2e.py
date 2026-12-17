# tests_e2e/test_e2e.py - Playwright end-to-end tests against the real dev server.
# Runs without an LLM key (library mode / calculator / ingestion / admin only).
import re

from playwright.sync_api import expect

OWNER = {"name": "Ada Owner", "email": "ada@example.com", "password": "correct-horse-1"}


def ui_login(page, base_url, email=OWNER["email"], password=OWNER["password"]):
    page.goto(base_url + "/index.html")
    page.wait_for_selector("#accountBar:not([hidden]), #authForm:not([hidden])", timeout=20000)
    if page.is_visible("#accountBar"):
        page.wait_for_function("() => !document.getElementById('chatInput').disabled", timeout=15000)
        return
    page.fill("#authEmail", email)
    page.fill("#authPassword", password)
    page.click("#authSubmit")
    page.wait_for_selector("#accountBar:not([hidden])", timeout=20000)
    page.wait_for_function("() => !document.getElementById('chatInput').disabled", timeout=15000)


def ask(page, text):
    page.fill("#chatInput", text)
    page.press("#chatInput", "Enter")
    page.wait_for_timeout(250)
    page.wait_for_function("() => !document.getElementById('chatInput').disabled", timeout=30000)
    page.wait_for_timeout(200)


def last_bot(page):
    return page.locator("#chatMessages .message-bot:not(.welcome)").last


def bot_exchanges(page):
    return page.locator("#chatMessages .message-bot:not(.welcome)").count()


def test_01_first_run_setup_history_reload_and_calculator(page, base_url):
    page.goto(base_url + "/index.html")
    expect(page.locator("#authGateTitle")).to_have_text("Create the owner account")
    page.fill("#authName", OWNER["name"])
    page.fill("#authEmail", OWNER["email"])
    page.fill("#authPassword", OWNER["password"])
    page.click("#authSubmit")
    page.wait_for_selector("#accountBar:not([hidden])", timeout=20000)
    expect(page.locator("#accountWho")).to_contain_text(OWNER["email"])
    page.wait_for_function("() => !document.getElementById('chatInput').disabled", timeout=15000)

    # library answer (no LLM needed in a fresh workspace)
    ask(page, "what documents do you have?")
    expect(last_bot(page)).to_contain_text("No documents are uploaded yet")
    # Edit + Regenerate actions appear on the newest exchange
    expect(page.locator("#chatMessages .msg-actions button")).to_have_count(2)

    # deterministic calculator tool (no LLM) -> Tool Mode
    ask(page, "What is 12*12 + 4?")
    expect(last_bot(page)).to_contain_text("12*12+4 = 148")
    expect(page.locator("#chatModeIndicator")).to_contain_text("Tool Mode")
    expect(last_bot(page).locator(".mode-indicator")).to_have_text("🧮")

    # history panel
    page.click("#historyToggleBtn")
    expect(page.locator("#historyList .history-item")).to_have_count(1)
    expect(page.locator("#historyList .history-item.active")).to_have_count(1)

    # reload restores the conversation from the server
    page.reload()
    page.wait_for_selector("#accountBar:not([hidden])", timeout=20000)
    page.wait_for_function(
        "() => [...document.querySelectorAll('#chatMessages .message-bot:not(.welcome)')].length >= 2",
        timeout=15000)
    expect(last_bot(page)).to_contain_text("12*12+4 = 148")
    expect(page.locator("#chatMessages .msg-actions button")).to_have_count(2)


def test_02_upload_library_and_edit_regenerate(page, base_url):
    ui_login(page, base_url)
    page.click('[data-action="uploadTestDocument"]')
    page.wait_for_function(
        "() => [...document.querySelectorAll('#fileList .file-status')].some(s => s.textContent.includes('Success'))",
        timeout=45000)
    expect(page.locator(".file-status").last).to_contain_text(re.compile("Success"))
    page.wait_for_function("() => document.getElementById('docCount').textContent === '1'", timeout=15000)

    ask(page, "what documents do you have?")
    expect(last_bot(page)).to_contain_text("1 document(s) stored")
    expect(page.locator("#chatMessages .message-user")).to_have_count(1)

    # Regenerate replaces the exchange (still one user + one bot answer)
    page.locator("#chatMessages .msg-actions button").filter(has_text="Regenerate").click()
    page.wait_for_function("() => !document.getElementById('chatInput').disabled", timeout=30000)
    page.wait_for_timeout(300)
    expect(page.locator("#chatMessages .message-user")).to_have_count(1)
    expect(page.locator("#chatMessages .message-bot:not(.welcome)")).to_have_count(1)
    expect(last_bot(page)).to_contain_text("1 document(s) stored")

    # Edit the prompt inline and regenerate
    page.locator("#chatMessages .msg-actions button").filter(has_text="Edit").click()
    page.wait_for_selector("#chatMessages .msg-edit textarea", timeout=5000)
    page.fill("#chatMessages .msg-edit textarea", "how many documents are there?")
    page.locator("#chatMessages .msg-edit button").filter(has_text="Save").click()
    page.wait_for_function(
        "() => [...document.querySelectorAll('#chatMessages .message-user')].some(m => m.textContent.includes('how many documents are there?'))",
        timeout=30000)
    page.wait_for_function("() => !document.getElementById('chatInput').disabled", timeout=30000)
    page.wait_for_timeout(300)
    expect(last_bot(page)).to_contain_text("1 document(s) stored")
    expect(page.locator("#chatMessages .message-user")).to_have_count(1)

    # persisted across reload
    page.reload()
    page.wait_for_selector("#accountBar:not([hidden])", timeout=20000)
    page.wait_for_function(
        "() => [...document.querySelectorAll('#chatMessages .message-user')].some(m => m.textContent.includes('how many documents are there?'))",
        timeout=15000)


def test_03_share_link_is_read_only(page, context, base_url):
    ui_login(page, base_url)
    ask(page, "what documents do you have?")
    page.once("dialog", lambda dialog: dialog.accept())
    page.click("#shareChatBtn")
    page.wait_for_function("() => document.getElementById('systemOutput').style.display === 'block'", timeout=10000)
    text = page.locator("#systemOutput").text_content()
    match = re.search(r"https?://\S+", text or "")
    assert match, f"no share URL in system output: {text!r}"

    shared = context.new_page()
    shared.goto(match.group(0))
    expect(shared.locator("#sharedTitle")).to_contain_text("what documents do you have?")
    expect(shared.locator("#sharedMessages .message")).to_have_count(2)
    expect(shared.locator("#sharedMessages")).to_contain_text("1 document(s) stored")
    assert shared.locator("#chatInput").count() == 0       # read-only: no input box
    assert shared.locator("a[href='index.html']").count() >= 1
    shared.close()


def test_04_admin_signin_users_workspaces_audit_usage(page, base_url):
    page.goto(base_url + "/admin.html")
    page.wait_for_selector("#loginForm:not([hidden])", timeout=20000)
    page.fill("#loginEmail", OWNER["email"])
    page.fill("#loginPassword", OWNER["password"])
    page.click("#loginSubmit")
    page.wait_for_selector("#accountBar:not([hidden])", timeout=20000)
    page.wait_for_selector("#stats .stat", timeout=15000)

    # Users & Workspaces: create a workspace and a user
    page.click('.tab[data-tab="users"]')
    page.wait_for_function("() => document.getElementById('detail').innerText.includes('Users & Workspaces')", timeout=15000)
    page.fill('input[placeholder="New workspace name"]', "Cardiology")
    page.locator("#detail button").filter(has_text="Create workspace").click()
    page.wait_for_function("() => document.querySelectorAll('#detail .ws-card h4').length >= 2", timeout=15000)
    expect(page.locator("#detail")).to_contain_text("Cardiology")
    page.fill('input[placeholder="Name"]', "Dr. House")
    page.fill('input[placeholder="user@example.com"]', "house@example.com")
    page.fill('input[placeholder="Password (8+ chars)"]', "diagnose-me-1")
    page.locator("#detail button").filter(has_text="Add user").click()
    page.wait_for_function("() => document.getElementById('detail').innerText.includes('house@example.com')", timeout=15000)

    # Audit Log shows the mutations
    page.click('.tab[data-tab="audit"]')
    page.wait_for_function("() => document.getElementById('detail').innerText.includes('Audit Log')", timeout=15000)
    expect(page.locator("#detail")).to_contain_text("workspace.create")
    expect(page.locator("#detail")).to_contain_text("user.create")

    # Usage & Limits tab
    page.click('.tab[data-tab="usage"]')
    page.wait_for_function("() => document.getElementById('detail').innerText.includes('Usage, Cost & Limits')", timeout=15000)
    expect(page.locator("#detail")).to_contain_text("requests today")
    expect(page.locator("#detail")).to_contain_text("Workspace daily limits")

    # Connectors tab renders its form/table
    page.click('.tab[data-tab="connectors"]')
    page.wait_for_function("() => document.getElementById('detail').innerText.includes('Add URL connector')", timeout=15000)

    # Documents & Agents tab lists the ingestion job from the upload test
    page.click('.tab[data-tab="documents"]')
    page.wait_for_function("() => document.getElementById('detail').innerText.includes('Ingestion jobs')", timeout=15000)
    expect(page.locator("#detail")).to_contain_text("ready")

    # session persists across reload (cookie)
    page.reload()
    page.wait_for_selector("#accountBar:not([hidden])", timeout=20000)
    expect(page.locator("#accountWho")).to_contain_text(OWNER["email"])


def test_05_metrics_endpoint_requires_admin(page, base_url):
    anon = page.request.get(base_url + "/api/metrics")
    assert anon.status == 401
    ok = page.request.get(base_url + "/api/metrics", headers={"X-Admin-Key": "e2e-admin-key"})
    assert ok.status == 200
    text = ok.text()
    assert "rag_http_requests_total" in text and "rag_chat_requests_total" in text


def test_06_history_delete_starts_fresh(page, base_url):
    ui_login(page, base_url)
    ask(page, "what documents do you have?")
    page.click("#historyToggleBtn")
    expect(page.locator("#historyList .history-item").first).to_be_visible()
    before = page.locator("#historyList .history-item").count()
    assert before >= 1
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#historyList .history-item .history-del").first.click()
    page.wait_for_function(
        f"() => document.querySelectorAll('#historyList .history-item').length === {before - 1}",
        timeout=15000)
    expect(page.locator("#chatMessages .message-user")).to_have_count(0)
