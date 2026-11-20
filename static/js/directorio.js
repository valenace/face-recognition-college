/**
 * directorio.js — registro facial del estudiante.
 *
 * Tres pasos: datos, captura (archivo o cámara) y resultado. Ambos modos
 * envían el video a POST /api/registro-facial/; el backend extrae el vector y
 * descarta el archivo.
 */
(function () {
    // ── DOM ────────────────────────────────────────────────────
    const modal        = document.getElementById('modal-registro');
    const modalContent = document.getElementById('modal-content');
    const btnAbrir     = document.getElementById('btn-abrir-modal');
    const btnCerrar    = document.getElementById('btn-cerrar-modal');
    const form         = document.getElementById('form-registro');
    const btnSubmit    = document.getElementById('btn-submit');
    const submitIcon   = document.getElementById('submit-icon');
    const submitText   = document.getElementById('submit-text');
    const feedback     = document.getElementById('feedback');
    const inputCarnet  = document.getElementById('input-carnet');
    const inputNombre  = document.getElementById('input-nombre');
    const inputSobrescribir = document.getElementById('input-sobrescribir');
    const modalTitulo  = document.getElementById('modal-titulo');
    const modalSubtitulo = document.getElementById('modal-subtitulo');

    const paneles      = Array.from(form.querySelectorAll('[data-panel]'));
    const pasos        = Array.from(document.querySelectorAll('#pasos [data-paso]'));
    const btnContinuar = document.getElementById('btn-continuar');
    const btnVolver    = document.getElementById('btn-volver-paso1');

    const tabArchivo   = document.getElementById('tab-archivo');
    const tabCamara    = document.getElementById('tab-camara');
    const panelArchivo = document.getElementById('panel-archivo');
    const panelCamara  = document.getElementById('panel-camara');

    const inputVideo   = document.getElementById('input-video');
    const placeholder  = document.getElementById('upload-placeholder');
    const selected     = document.getElementById('upload-selected');
    const fileName     = document.getElementById('video-filename');
    const fileSize     = document.getElementById('video-filesize');

    const camPreview   = document.getElementById('cam-preview');
    const btnRec       = document.getElementById('btn-rec');
    const btnRecText   = document.getElementById('btn-rec-text');
    const btnStopRec   = document.getElementById('btn-stop-rec');
    const recIndicator = document.getElementById('rec-indicator');
    const recTimer     = document.getElementById('rec-timer');
    const camStatus    = document.getElementById('cam-status');

    const resultadoMensaje  = document.getElementById('resultado-mensaje');
    const resultadoMuestras = document.getElementById('resultado-muestras');
    const btnCerrarResultado = document.getElementById('btn-cerrar-resultado');

    let modoActivo = 'archivo'; // 'archivo' | 'camara'
    let pasoActual = 1;
    let mediaStream = null;
    let mediaRecorder = null;
    let recordedChunks = [];
    let recordedBlob = null;
    let timerInterval = null;
    let recSeconds = 0;
    let luzAdecuada = false;
    let luzInterval = null;

    const esDemo = !!document.getElementById('demo-flag');

    // Enter en el paso 1 avanza en lugar de enviar el formulario.
    form.addEventListener('keydown', (evento) => {
        if (evento.key === 'Enter' && pasoActual === 1) {
            evento.preventDefault();
            btnContinuar.click();
        }
    });

    // ── PASOS ─────────────────────────────────────────────────
    const activo = ['bg-brand-blue', 'text-white'];
    const inactivo = ['bg-slate-200', 'dark:bg-zinc-700', 'text-slate-500'];
    const textoActivo = ['text-slate-700', 'dark:text-zinc-200'];
    const textoInactivo = ['text-slate-400'];

    function irAPaso(paso) {
        pasoActual = paso;
        paneles.forEach((panel) => {
            panel.classList.toggle('hidden', panel.dataset.panel !== String(paso));
        });
        pasos.forEach((item) => {
            const numero = item.querySelector('.paso-numero');
            const texto = item.querySelector('.paso-texto');
            const activoAqui = Number(item.dataset.paso) <= paso;
            numero.classList.remove(...activo, ...inactivo);
            texto.classList.remove(...textoActivo, ...textoInactivo);
            numero.classList.add(...(activoAqui ? activo : inactivo));
            texto.classList.add(...(activoAqui ? textoActivo : textoInactivo));
        });
    }

    btnContinuar.addEventListener('click', () => {
        const carnet = inputCarnet.value.trim();
        const nombre = inputNombre.value.trim();
        if (!carnet || !nombre) {
            mostrarFeedback('error', 'Completa la matrícula y el nombre del estudiante.');
            return;
        }
        if (!/^[a-zA-Z0-9_-]+$/.test(carnet)) {
            mostrarFeedback('error', 'La matrícula solo puede tener letras, números, guiones y guiones bajos.');
            return;
        }
        feedback.classList.add('hidden');
        irAPaso(2);
    });

    btnVolver.addEventListener('click', () => irAPaso(1));

    // ── MODAL ─────────────────────────────────────────────────
    function abrirModal() {
        modal.classList.remove('hidden');
        modal.classList.add('flex');
        requestAnimationFrame(() => {
            modal.style.opacity = '1';
            modalContent.classList.remove('scale-95');
            modalContent.classList.add('scale-100');
        });
    }

    function cerrarModal(recargar) {
        modal.style.opacity = '0';
        modalContent.classList.remove('scale-100');
        modalContent.classList.add('scale-95');
        setTimeout(() => {
            modal.classList.add('hidden');
            modal.classList.remove('flex');
            stopCamera();
            resetForm();
            if (recargar) window.location.reload();
        }, 300);
    }

    btnAbrir.addEventListener('click', () => {
        resetForm();
        abrirModal();
    });
    btnCerrar.addEventListener('click', () => cerrarModal(false));
    btnCerrarResultado.addEventListener('click', () => cerrarModal(true));
    modal.addEventListener('click', (e) => { if (e.target === modal) cerrarModal(false); });
    document.addEventListener('keydown', (e) => {
        if (e.key === 'Escape' && !modal.classList.contains('hidden')) cerrarModal(false);
    });

    // Filas con estudiante ya creado: abren el modal con los datos cargados.
    document.querySelectorAll('.btn-registrar').forEach((btn) => {
        btn.addEventListener('click', () => {
            resetForm();
            inputCarnet.value = btn.dataset.carnet || '';
            inputCarnet.disabled = true;
            inputNombre.value = btn.dataset.nombre || '';
            // El usuario ya existe en el sistema: se completa o reemplaza su vector.
            inputSobrescribir.value = '1';
            const actualizar = btn.dataset.modo === 'actualizar';
            modalTitulo.textContent = actualizar ? 'Actualizar registro facial' : 'Registrar rostro';
            modalSubtitulo.textContent = actualizar
                ? 'El vector anterior se reemplaza por el nuevo'
                : 'Completa el registro facial del estudiante';
            submitText.textContent = actualizar ? 'Actualizar registro' : 'Registrar rostro';
            abrirModal();
        });
    });

    // ── TABS ──────────────────────────────────────────────────
    const tabActiva = 'bg-white dark:bg-zinc-700 shadow-sm text-brand-blue dark:text-brand-yellow';
    const tabInactiva = 'text-slate-500 dark:text-zinc-400 hover:text-slate-700';

    tabArchivo.addEventListener('click', () => {
        modoActivo = 'archivo';
        panelArchivo.classList.remove('hidden');
        panelCamara.classList.add('hidden');
        tabArchivo.className = `flex-1 py-2 px-4 rounded-lg text-sm font-semibold transition-all ${tabActiva}`;
        tabCamara.className = `flex-1 py-2 px-4 rounded-lg text-sm font-semibold transition-all ${tabInactiva}`;
        stopCamera();
        recordedBlob = null;
        actualizarChecklist();
    });

    tabCamara.addEventListener('click', async () => {
        modoActivo = 'camara';
        panelCamara.classList.remove('hidden');
        panelArchivo.classList.add('hidden');
        tabCamara.className = `flex-1 py-2 px-4 rounded-lg text-sm font-semibold transition-all ${tabActiva}`;
        tabArchivo.className = `flex-1 py-2 px-4 rounded-lg text-sm font-semibold transition-all ${tabInactiva}`;
        recordedBlob = null;
        await initCamera();
        actualizarChecklist();
    });

    // ── CÁMARA ────────────────────────────────────────────────
    async function initCamera() {
        try {
            camStatus.textContent = 'Solicitando acceso a la cámara...';
            mediaStream = await navigator.mediaDevices.getUserMedia({
                video: { facingMode: 'user', width: { ideal: 640 }, height: { ideal: 480 } },
                audio: false,
            });
            camPreview.srcObject = mediaStream;
            camStatus.textContent = 'Cámara lista. Graba al menos 5 segundos mostrando el rostro.';
            camStatus.classList.remove('text-red-500');
            iniciarMedicionLuz();
        } catch (err) {
            camStatus.textContent = 'No se pudo acceder a la cámara: ' + err.message;
            camStatus.classList.add('text-red-500');
        }
        actualizarChecklist();
    }

    function stopCamera() {
        if (mediaStream) {
            mediaStream.getTracks().forEach((t) => t.stop());
            mediaStream = null;
        }
        if (camPreview) camPreview.srcObject = null;
        clearInterval(luzInterval);
        luzInterval = null;
        luzAdecuada = false;
        stopRecording();
    }

    // ── LUZ ───────────────────────────────────────────────────
    function iniciarMedicionLuz() {
        clearInterval(luzInterval);
        const lienzo = document.createElement('canvas');
        lienzo.width = 64;
        lienzo.height = 48;
        const ctx = lienzo.getContext('2d', { willReadFrequently: true });

        luzInterval = setInterval(() => {
            if (!mediaStream || !camPreview.videoWidth) return;
            ctx.drawImage(camPreview, 0, 0, lienzo.width, lienzo.height);
            const datos = ctx.getImageData(0, 0, lienzo.width, lienzo.height).data;
            let suma = 0;
            for (let i = 0; i < datos.length; i += 4) {
                suma += 0.299 * datos[i] + 0.587 * datos[i + 1] + 0.114 * datos[i + 2];
            }
            const promedio = suma / (datos.length / 4);
            luzAdecuada = promedio >= 70;
            actualizarChecklist();
        }, 700);
    }

    // ── GRABACIÓN ─────────────────────────────────────────────
    btnRec.addEventListener('click', () => {
        if (!mediaStream) return;
        recordedChunks = [];
        recordedBlob = null;
        recSeconds = 0;

        const candidatos = [
            'video/webm;codecs=vp9',
            'video/webm;codecs=vp8',
            'video/webm',
            'video/mp4',
        ];
        const mimeType = candidatos.find((tipo) => MediaRecorder.isTypeSupported(tipo)) || '';
        mediaRecorder = new MediaRecorder(mediaStream, mimeType ? { mimeType } : undefined);

        mediaRecorder.ondataavailable = (e) => {
            if (e.data.size > 0) recordedChunks.push(e.data);
        };
        mediaRecorder.onstop = () => {
            recordedBlob = new Blob(recordedChunks, { type: mimeType || 'video/webm' });
            camStatus.textContent = `Grabación lista: ${(recordedBlob.size / (1024 * 1024)).toFixed(2)} MB — ${recSeconds}s`;
            camStatus.classList.remove('text-red-500');
            camStatus.classList.add('text-emerald-500');
            actualizarChecklist();
        };

        mediaRecorder.start(1000);
        recIndicator.classList.remove('hidden');
        btnRec.disabled = true;
        btnRec.classList.add('opacity-50');
        btnStopRec.disabled = false;
        btnStopRec.classList.remove('opacity-50', 'bg-slate-300', 'dark:bg-zinc-700', 'text-slate-500');
        btnStopRec.classList.add('bg-zinc-800', 'text-white', 'hover:bg-zinc-900');

        timerInterval = setInterval(() => {
            recSeconds++;
            const m = String(Math.floor(recSeconds / 60)).padStart(2, '0');
            const s = String(recSeconds % 60).padStart(2, '0');
            recTimer.textContent = `${m}:${s}`;
        }, 1000);

        camStatus.textContent = 'Grabando... muestra el rostro de frente.';
        camStatus.classList.remove('text-emerald-500');
        actualizarChecklist();
    });

    btnStopRec.addEventListener('click', stopRecording);

    function stopRecording() {
        if (mediaRecorder && mediaRecorder.state !== 'inactive') {
            mediaRecorder.stop();
        }
        recIndicator.classList.add('hidden');
        btnRec.disabled = false;
        btnRec.classList.remove('opacity-50');
        btnStopRec.disabled = true;
        btnStopRec.classList.add('opacity-50');
        clearInterval(timerInterval);
    }

    // ── CHECKLIST ─────────────────────────────────────────────
    function marcar(check, estado) {
        const item = document.querySelector(`[data-check="${check}"]`);
        if (!item) return;
        const circulo = item.querySelector('span');
        item.classList.remove('text-slate-400', 'text-emerald-600', 'dark:text-emerald-400', 'text-amber-600');
        circulo.classList.remove('border-slate-300', 'dark:border-zinc-600', 'border-emerald-500', 'bg-emerald-500', 'text-white');
        if (estado === 'ok') {
            item.classList.add('text-emerald-600', 'dark:text-emerald-400');
            circulo.classList.add('border-emerald-500', 'bg-emerald-500', 'text-white');
            circulo.textContent = '✓';
        } else {
            item.classList.add('text-slate-400');
            circulo.classList.add('border-slate-300', 'dark:border-zinc-600');
            circulo.textContent = '·';
        }
    }

    function actualizarChecklist() {
        if (modoActivo === 'archivo') {
            marcar('fuente', inputVideo.files && inputVideo.files.length ? 'ok' : '');
            marcar('luz', '');
            marcar('duracion', '');
        } else {
            marcar('fuente', mediaStream ? 'ok' : '');
            marcar('luz', luzAdecuada ? 'ok' : '');
            marcar('duracion', recordedBlob || (mediaRecorder && mediaRecorder.state === 'recording') ? 'ok' : '');
        }
    }

    // ── ARCHIVO ───────────────────────────────────────────────
    inputVideo.addEventListener('change', () => {
        if (inputVideo.files.length > 0) {
            const file = inputVideo.files[0];
            placeholder.classList.add('hidden');
            selected.classList.remove('hidden');
            fileName.textContent = file.name;
            fileSize.textContent = (file.size / (1024 * 1024)).toFixed(2) + ' MB';
        } else {
            placeholder.classList.remove('hidden');
            selected.classList.add('hidden');
        }
        actualizarChecklist();
    });

    // ── SUBMIT ────────────────────────────────────────────────
    form.addEventListener('submit', async (e) => {
        e.preventDefault();
        if (pasoActual !== 2) return;
        if (esDemo) {
            window.alert('Esta vista es de demostración: los cambios no se guardan.');
            return;
        }
        feedback.classList.add('hidden');

        if (modoActivo === 'archivo' && (!inputVideo.files || inputVideo.files.length === 0)) {
            mostrarFeedback('error', 'Selecciona un archivo de video.');
            return;
        }
        if (modoActivo === 'camara') {
            if (!recordedBlob) {
                mostrarFeedback('error', 'Graba un video desde la cámara primero.');
                return;
            }
            if (recSeconds < 5) {
                mostrarFeedback('error', 'La grabación debe durar al menos 5 segundos.');
                return;
            }
        }

        btnSubmit.disabled = true;
        submitIcon.innerHTML = '<circle class="opacity-25" cx="12" cy="12" r="10" stroke="currentColor" stroke-width="4"></circle><path class="opacity-75" fill="currentColor" d="M4 12a8 8 0 018-8V0C5.373 0 0 5.373 0 12h4zm2 5.291A7.962 7.962 0 014 12H0c0 3.042 1.135 5.824 3 7.938l3-2.647z"></path>';
        submitIcon.classList.add('animate-spin');
        submitText.textContent = 'Procesando el rostro...';

        const formData = new FormData();
        formData.append('carnet', inputCarnet.value.trim());
        formData.append('nombre_completo', inputNombre.value.trim());
        if (inputSobrescribir.value) formData.append('sobrescribir', inputSobrescribir.value);

        if (modoActivo === 'archivo') {
            formData.append('video', inputVideo.files[0]);
        } else {
            formData.append('video', recordedBlob, 'registro_facial.webm');
        }

        const csrfToken = form.querySelector('[name=csrfmiddlewaretoken]').value;

        try {
            const response = await fetch('/api/registro-facial/', {
                method: 'POST',
                headers: { 'X-CSRFToken': csrfToken },
                body: formData,
            });
            const data = await response.json();

            if (data.exito) {
                resultadoMensaje.textContent = data.mensaje || 'El estudiante ya puede ser reconocido por el motor.';
                resultadoMuestras.textContent = data.estudiante && data.estudiante.muestras_biometricas
                    ? data.estudiante.muestras_biometricas
                    : '—';
                irAPaso(3);
            } else {
                const msg = data.mensaje || Object.values(data.errores || {}).join(' · ');
                mostrarFeedback('error', msg);
            }
        } catch (err) {
            mostrarFeedback('error', `Error de conexión: ${err.message}`);
        } finally {
            btnSubmit.disabled = false;
            submitIcon.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path>';
            submitIcon.classList.remove('animate-spin');
            submitText.textContent = inputSobrescribir.value ? 'Actualizar registro' : 'Registrar rostro';
        }
    });

    // ── HELPERS ───────────────────────────────────────────────
    function mostrarFeedback(tipo, mensaje) {
        feedback.className = 'rounded-xl p-4 text-sm font-medium border';
        if (tipo === 'success') {
            feedback.classList.add('bg-emerald-50', 'text-emerald-700', 'border-emerald-200', 'dark:bg-emerald-900/20', 'dark:text-emerald-400', 'dark:border-emerald-800');
        } else {
            feedback.classList.add('bg-red-50', 'text-red-700', 'border-red-200', 'dark:bg-red-900/20', 'dark:text-red-400', 'dark:border-red-800');
        }
        feedback.textContent = mensaje;
        feedback.classList.remove('hidden');
    }

    function resetForm() {
        form.reset();
        inputCarnet.disabled = false;
        inputSobrescribir.value = '';
        modalTitulo.textContent = 'Registrar rostro';
        modalSubtitulo.textContent = 'Datos del estudiante y captura del rostro';
        submitText.textContent = 'Registrar rostro';
        feedback.className = 'hidden rounded-xl p-4 text-sm font-medium border';
        placeholder.classList.remove('hidden');
        selected.classList.add('hidden');
        recordedBlob = null;
        recordedChunks = [];
        recSeconds = 0;
        recTimer.textContent = '00:00';
        camStatus.textContent = '';
        camStatus.classList.remove('text-emerald-500', 'text-red-500');
        btnSubmit.disabled = false;
        submitIcon.innerHTML = '<path stroke-linecap="round" stroke-linejoin="round" stroke-width="2" d="M5 13l4 4L19 7"></path>';
        submitIcon.classList.remove('animate-spin');
        irAPaso(1);
        tabArchivo.click();
    }

    // ── BÚSQUEDA ──────────────────────────────────────────────
    const buscador = document.getElementById('buscar-estudiante');
    const sinResultados = document.getElementById('sin-resultados');
    if (buscador) {
        buscador.addEventListener('input', () => {
            const termino = buscador.value.trim().toLowerCase();
            let visibles = 0;
            document.querySelectorAll('#tabla-estudiantes tr[data-busqueda]').forEach((fila) => {
                const coincide = !termino || fila.dataset.busqueda.includes(termino);
                fila.classList.toggle('hidden', !coincide);
                if (coincide) visibles++;
            });
            if (sinResultados) sinResultados.classList.toggle('hidden', visibles > 0);
        });
    }

    // Guarda del modo demostración: ningún formulario escribe en la base.
    if (esDemo) {
        document.addEventListener('submit', (evento) => {
            evento.preventDefault();
            window.alert('Esta vista es de demostración: los cambios no se guardan.');
        }, true);
    }
})();
