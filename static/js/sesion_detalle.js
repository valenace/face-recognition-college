/**
 * sesion_detalle.js — visor de capturas de la sesión y guarda del modo demo.
 */
(function () {
    const visor = document.getElementById('visor-captura');
    const imagen = document.getElementById('visor-imagen');
    const meta = document.getElementById('visor-meta');
    const cerrar = document.getElementById('cerrar-visor');

    function abrirVisor(boton) {
        if (!visor || !imagen) return;
        imagen.src = boton.dataset.src || '';
        meta.textContent = `${boton.dataset.titulo || ''}${boton.dataset.meta ? ' · ' + boton.dataset.meta : ''}`;
        visor.classList.remove('hidden');
        visor.classList.add('flex');
    }

    function cerrarVisor() {
        if (!visor) return;
        visor.classList.add('hidden');
        visor.classList.remove('flex');
        if (imagen) imagen.src = '';
    }

    document.querySelectorAll('.captura-zoom').forEach((boton) => {
        boton.addEventListener('click', () => abrirVisor(boton));
    });

    if (cerrar) cerrar.addEventListener('click', cerrarVisor);
    if (visor) {
        visor.addEventListener('click', (evento) => {
            if (evento.target === visor) cerrarVisor();
        });
    }
    document.addEventListener('keydown', (evento) => {
        if (evento.key === 'Escape') cerrarVisor();
    });

    // Modo demostración: las acciones no escriben en la base. La guarda no se
    // muestra en pantalla; solo aparece si alguien intenta guardar un cambio.
    if (document.getElementById('demo-flag')) {
        document.addEventListener('submit', (evento) => {
            evento.preventDefault();
            window.alert('Esta vista es de demostración: los cambios no se guardan.');
        }, true);
    }
})();
