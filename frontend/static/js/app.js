// app.js
document.addEventListener('DOMContentLoaded', () => {
    // Dismiss flash messages automatically after 5 seconds
    const flashMessages = document.querySelectorAll('.fixed .glass-card');
    flashMessages.forEach(msg => {
        setTimeout(() => {
            msg.style.opacity = '0';
            msg.style.transform = 'translate3d(0, -20px, 0)';
            msg.style.transition = 'all 0.5s ease';
            setTimeout(() => {
                msg.remove();
            }, 500);
        }, 5000);
    });
});
