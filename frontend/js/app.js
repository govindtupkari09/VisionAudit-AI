// PAGE NAVIGATION

function showPage(pageId) {

    document.querySelectorAll('.page').forEach(page => {
        page.classList.remove('active');
    });

    document.querySelectorAll('.nav-link').forEach(link => {
        link.classList.remove('active');
    });

    document.getElementById(pageId).classList.add('active');

    const activeLink = document.querySelector(
        `[data-page="${pageId}"]`
    );

    if (activeLink) {
        activeLink.classList.add('active');
    }

    document.getElementById('page-title').textContent =
        pageId.charAt(0).toUpperCase() + pageId.slice(1);

    if (window.lucide) {
        lucide.createIcons();
    }
}


// SIDEBAR EVENTS

document.querySelectorAll('.nav-link').forEach(link => {

    link.addEventListener('click', function(event) {

        event.preventDefault();

        showPage(this.dataset.page);

    });

});


// IMAGE COLLECTION PREVIEW

function startCollection() {

    const category = document.getElementById('image-category').value;

    const target = document.getElementById('image-target').value;

    const message = document.getElementById('collection-message');

    if (!target || Number(target) < 1) {
        message.textContent = 'Please enter a valid image target.';
        return;
    }

    message.textContent =
        `Configuration saved for ${target} ${category}. Backend integration pending.`;
}


// CHAT INTERFACE PREVIEW

document.getElementById('chat-form').addEventListener('submit', function(event) {

    event.preventDefault();

    const input = document.getElementById('chat-input');

    const messages = document.getElementById('chat-messages');

    const question = input.value.trim();

    if (!question) return;

    const userMessage = document.createElement('div');

    userMessage.className = 'user-message';

    userMessage.textContent = question;

    messages.appendChild(userMessage);

    const botMessage = document.createElement('div');

    botMessage.className = 'bot-message';

    botMessage.textContent =
        'AI Auditor backend is not connected yet. This interface will be connected to the RAG pipeline.';

    messages.appendChild(botMessage);

    input.value = '';

    messages.scrollTop = messages.scrollHeight;

});


// INITIALIZE

if (window.lucide) {
    lucide.createIcons();
}