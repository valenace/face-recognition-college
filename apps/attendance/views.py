from django.shortcuts import render, redirect, get_object_or_404
from django.contrib.auth import get_user_model
from django.contrib.auth.decorators import login_required
from django.views import View
from django.views.generic import ListView, DetailView
from django.db.models import Count, Q
from django.core.exceptions import PermissionDenied
from django.http import JsonResponse
from django.utils import timezone
import json
from apps.users.permissions import RoleRequiredMixin, role_required
from apps.attendance.models import FaceEmbedding, RegistroAsistencia, SesionClase
from apps.academic.models import Estudiante, Inscripcion
from core.demo_contexto import (
    contexto_demo_directorio,
    contexto_demo_sesion,
    es_modo_demo,
)

# Similitud por debajo de la cual una asistencia necesita revisión humana: la
# banda 0.30–0.40 vive en `RegistroAsistencia.en_revision`.
DIAS_SEMANA = ["lunes", "martes", "miércoles", "jueves", "viernes", "sábado", "domingo"]


User = get_user_model()





@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def live_attendance(request):
    sesiones = (
        SesionClase.objects.filter(estado=SesionClase.Estado.EN_CURSO)
        .select_related(
            "asignacion_clase__asignatura",
            "asignacion_clase__seccion",
            "asignacion_clase__profesor",
        )
        .order_by("-fecha", "-id")
    )
    return render(request, "attendance/live.html", {"sesiones": sesiones})


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def crear_sesion_demo_view(request):
    """Crea una nueva sesión desde el control en vivo o desde el listado de sesiones."""
    if request.method != "POST":
        return redirect("live_attendance")

    from core.sesion_demo import crear_sesion_demo

    crear_sesion_demo()
    siguiente = request.POST.get("next") or "live_attendance"
    if siguiente not in {"live_attendance", "sesiones"}:
        siguiente = "live_attendance"
    return redirect(siguiente)


def _borrar_sesion_y_archivos(sesion):
    """Borra las capturas en disco de la sesión y elimina la sesión (y andamiaje demo si aplica)."""
    from core.sesion_demo import limpiar_sesion_demo

    for reg in sesion.asistencias.all():
        if reg.captura_fraude:
            reg.captura_fraude.delete(save=False)

    if sesion.asignacion_clase.asignatura.codigo == "DEMO-FLUJO":
        limpiar_sesion_demo(sesion)
    else:
        sesion.delete()


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def eliminar_sesion(request, sesion_id):
    """Elimina una sesión específica y sus registros."""
    if request.method != "POST":
        return redirect("sesiones")

    sesion = get_object_or_404(
        SesionClase.objects.select_related("asignacion_clase__asignatura"),
        pk=sesion_id,
    )
    if not _puede_gestionar(request.user, sesion):
        return redirect("sesiones")
    _borrar_sesion_y_archivos(sesion)
    return redirect("sesiones")


@role_required("DIRECTOR", "DEVELOPER")
def eliminar_todas_sesiones(request):
    """Elimina todas las sesiones registradas. Solo un directivo o el desarrollador."""
    if request.method != "POST":
        return redirect("sesiones")

    for sesion in SesionClase.objects.select_related("asignacion_clase__asignatura").all():
        _borrar_sesion_y_archivos(sesion)
    return redirect("sesiones")


@login_required
def directorio(request):
    """Vista del directorio de estudiantes con registro facial."""
    if es_modo_demo(request):
        return render(request, "attendance/directorio.html", contexto_demo_directorio())

    estudiantes = list(
        User.objects.filter(role=User.Role.STUDENT)
        .select_related("face_data", "estudiante_perfil")
        .order_by("-date_joined")
    )
    con_biometria = sum(1 for estudiante in estudiantes if hasattr(estudiante, "face_data"))
    return render(request, "attendance/directorio.html", {
        "estudiantes": estudiantes,
        "con_biometria": con_biometria,
        "sin_biometria": len(estudiantes) - con_biometria,
        "es_demo": False,
    })


@login_required
def revocar_biometria(request, user_id):
    """Borra el vector facial del usuario (derecho de revocación).

    El usuario, su matrícula y su historial de asistencia se conservan; solo se
    elimina el vector y se recarga el índice del motor.
    """
    if request.method != "POST":
        return redirect("directorio")
    if not (
        request.user.is_superuser
        or request.user.role in (User.Role.DEVELOPER, User.Role.DIRECTOR, User.Role.COORDINATOR)
    ):
        return redirect("directorio")

    usuario = get_object_or_404(User, pk=user_id)
    FaceEmbedding.objects.filter(user=usuario).delete()
    try:
        from apps.attendance.api import _recargar_indice_global

        _recargar_indice_global()
    except Exception:
        pass
    return redirect("directorio")


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def sesiones(request):
    """Listado de sesiones con el resumen de su asistencia."""
    sesiones_qs = (
        SesionClase.objects.select_related(
            "asignacion_clase__asignatura",
            "asignacion_clase__seccion",
            "asignacion_clase__profesor",
        )
        .annotate(
            confirmados=Count(
                "asistencias",
                filter=Q(
                    asistencias__tipo_evento=RegistroAsistencia.TipoEvento.ASISTENCIA_NORMAL
                ),
                distinct=True,
            ),
            intrusos=Count(
                "asistencias",
                filter=Q(asistencias__tipo_evento=RegistroAsistencia.TipoEvento.INTRUSO),
                distinct=True,
            ),
            spoofing=Count(
                "asistencias",
                filter=Q(asistencias__tipo_evento=RegistroAsistencia.TipoEvento.SPOOFING),
                distinct=True,
            ),
        )
        .order_by("-fecha", "-id")
    )
    return render(request, "attendance/sesiones.html", {
        "sesiones": sesiones_qs,
        "puede_borrar_todas": (
            request.user.is_superuser
            or request.user.role in (User.Role.DIRECTOR, User.Role.DEVELOPER)
        ),
    })


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def sesion_detalle(request, sesion_id):
    """Detalle de una sesión: capturas de evidencia y revisión de asistencia."""
    sesion = get_object_or_404(
        SesionClase.objects.select_related(
            "asignacion_clase__asignatura",
            "asignacion_clase__seccion",
            "asignacion_clase__salon",
            "asignacion_clase__profesor",
        ),
        pk=sesion_id,
    )

    if es_modo_demo(request):
        estado = (
            "FINALIZADA" if request.GET.get("estado") == "finalizada" else "EN_CURSO"
        )
        contexto = contexto_demo_sesion(estado=estado)
        contexto["sesion"] = sesion
        return render(request, "attendance/sesion_detalle.html", contexto)

    registros = list(
        sesion.asistencias.select_related("estudiante__user").order_by(
            "tipo_evento", "hora_entrada", "id"
        )
    )

    # Nómina de la clase: quién está, quién falta y quién queda en la banda de
    # revisión (similitud 0.30–0.40), que el docente confirma o rechaza.
    inscritos = list(
        Inscripcion.objects.filter(asignacion_clase=sesion.asignacion_clase)
        .select_related("estudiante__user")
        .order_by("estudiante__user__last_name", "estudiante__user__first_name")
    )
    normales = {
        registro.estudiante_id: registro
        for registro in registros
        if registro.tipo_evento == RegistroAsistencia.TipoEvento.ASISTENCIA_NORMAL
        and registro.estudiante_id
    }
    presentes = sorted(
        normales.values(),
        key=lambda r: (r.estudiante.user.last_name, r.estudiante.user.first_name)
        if r.estudiante else "",
    )
    revision = [r for r in presentes if r.en_revision]
    ausentes = [
        inscripcion.estudiante
        for inscripcion in inscritos
        if inscripcion.estudiante_id not in normales
    ]
    desconocidos = [
        r for r in registros if r.tipo_evento == RegistroAsistencia.TipoEvento.INTRUSO
    ]
    suplantaciones = [
        r for r in registros if r.tipo_evento == RegistroAsistencia.TipoEvento.SPOOFING
    ]

    capturas = {captura.motivo: captura for captura in sesion.capturas.all()}
    capturas_lista = [
        {
            "motivo": "PLENA",
            "titulo": "Plena",
            "descripcion": "El momento con más identidades confirmadas.",
            "captura": capturas.get("PLENA"),
        },
        {
            "motivo": "ALEATORIA",
            "titulo": "Aleatoria",
            "descripcion": "Instante sorteado al iniciar la clase.",
            "captura": capturas.get("ALEATORIA"),
        },
        {
            "motivo": "CIERRE",
            "titulo": "Cierre",
            "descripcion": "Instante sorteado en el tramo final.",
            "captura": capturas.get("CIERRE"),
        },
    ]

    inicio_real = min(
        (r.hora_entrada for r in registros if r.hora_entrada), default=None
    )
    fin_real = max(
        (r.ultima_vez_visto for r in registros if r.ultima_vez_visto), default=None
    )

    asignacion = sesion.asignacion_clase
    profesor = asignacion.profesor
    vista = {
        "titulo": asignacion.asignatura.nombre,
        "seccion": asignacion.seccion.codigo,
        "aula": asignacion.salon.nombre if asignacion.salon_id else "",
        "profesor": profesor.get_full_name() or profesor.username,
        "fecha": sesion.fecha,
        "dia": DIAS_SEMANA[sesion.fecha.weekday()],
        "horario": (
            f"{asignacion.horario_inicio:%H:%M}–{asignacion.horario_fin:%H:%M}"
        ),
        "estado": sesion.estado,
        "inicio_real": inicio_real.strftime("%H:%M") if inicio_real else None,
        "fin_real": (
            fin_real.strftime("%H:%M")
            if sesion.estado == SesionClase.Estado.FINALIZADA and fin_real
            else None
        ),
        "motivo_fin": "",
    }

    resumen = {
        "confirmados": len(presentes),
        "intrusos": len(desconocidos),
        "spoofing": len(suplantaciones),
        "otra_seccion": sum(
            1
            for r in registros
            if r.tipo_evento == RegistroAsistencia.TipoEvento.OTRA_SECCION
        ),
        "rechazados": sum(
            1
            for r in registros
            if r.tipo_evento == RegistroAsistencia.TipoEvento.RECHAZADO
        ),
        "revision": len(revision),
        "ausentes": len(ausentes),
        "total_inscritos": len(inscritos),
    }

    return render(
        request,
        "attendance/sesion_detalle.html",
        {
            "sesion": sesion,
            "vista": vista,
            "registros": registros,
            "resumen": resumen,
            "puede_gestionar": _puede_gestionar(request.user, sesion),
            "presentes": presentes,
            "revision": revision,
            "ausentes": ausentes,
            "desconocidos": desconocidos,
            "suplantaciones": suplantaciones,
            "capturas": capturas,
            "capturas_lista": capturas_lista,
            "es_demo": False,
        },
    )


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def finalizar_sesion(request, sesion_id):
    """Cierra la sesión: pasa a FINALIZADA y copia la última marca a la salida."""
    if request.method != "POST":
        return redirect("sesion_detalle", sesion_id=sesion_id)

    sesion = get_object_or_404(SesionClase, pk=sesion_id)
    if not _puede_gestionar(request.user, sesion):
        return redirect("sesion_detalle", sesion_id=sesion_id)

    sesion.estado = SesionClase.Estado.FINALIZADA
    sesion.save(update_fields=["estado"])
    for registro in sesion.asistencias.all():
        if registro.ultima_vez_visto and not registro.hora_salida:
            registro.hora_salida = registro.ultima_vez_visto
            registro.save(update_fields=["hora_salida"])

    return redirect("sesion_detalle", sesion_id=sesion_id)


def _puede_gestionar(user, sesion):
    """El profesor dueño de la sesión o un directivo puede gestionarla.

    Las sesiones de demo (``DEMO-FLUJO``) son andamiaje de prueba compartido:
    cualquier profesor puede gestionarlas aunque el dueño nominal sea
    ``prof_flujo``.
    """
    if user.is_superuser or user.role in (
        User.Role.DEVELOPER, User.Role.DIRECTOR, User.Role.COORDINATOR
    ):
        return True
    if sesion.asignacion_clase.asignatura.codigo == "DEMO-FLUJO":
        return True
    return (
        user.role == User.Role.PROFESSOR
        and sesion.asignacion_clase.profesor_id == user.id
    )


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def marcar_presente(request, sesion_id, estudiante_id):
    """El docente marca manualmente la asistencia de un estudiante."""
    if request.method != "POST":
        return redirect("sesion_detalle", sesion_id=sesion_id)

    sesion = get_object_or_404(
        SesionClase.objects.select_related(
            "asignacion_clase__asignatura", "asignacion_clase__profesor"
        ),
        pk=sesion_id,
    )
    if not _puede_gestionar(request.user, sesion):
        return redirect("sesion_detalle", sesion_id=sesion_id)

    estudiante = get_object_or_404(Estudiante, pk=estudiante_id)
    ahora = timezone.localtime().time()
    RegistroAsistencia.objects.update_or_create(
        sesion=sesion,
        estudiante=estudiante,
        defaults={
            "hora_entrada": ahora,
            "ultima_vez_visto": ahora,
            "tipo_evento": RegistroAsistencia.TipoEvento.ASISTENCIA_NORMAL,
            "alerta_revisada": True,
            "notas_auditoria": "Marcado manualmente por el profesor.",
        },
    )
    return redirect("sesion_detalle", sesion_id=sesion_id)


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def resolver_revision(request, sesion_id, registro_id, accion):
    """Acepta o rechaza una asistencia de baja confianza (banda 0.30–0.40)."""
    if request.method != "POST":
        return redirect("sesion_detalle", sesion_id=sesion_id)

    sesion = get_object_or_404(
        SesionClase.objects.select_related(
            "asignacion_clase__asignatura", "asignacion_clase__profesor"
        ),
        pk=sesion_id,
    )
    if not _puede_gestionar(request.user, sesion):
        return redirect("sesion_detalle", sesion_id=sesion_id)

    registro = get_object_or_404(RegistroAsistencia, pk=registro_id, sesion=sesion)
    if accion == "aceptar":
        registro.alerta_revisada = True
        registro.notas_auditoria = "Similitud limite confirmada por el profesor."
        registro.save(update_fields=["alerta_revisada", "notas_auditoria"])
    elif accion == "rechazar":
        registro.tipo_evento = RegistroAsistencia.TipoEvento.RECHAZADO
        registro.alerta_revisada = True
        registro.notas_auditoria = "Rechazada por el profesor: falso positivo de identidad."
        registro.save(update_fields=["tipo_evento", "alerta_revisada", "notas_auditoria"])
    return redirect("sesion_detalle", sesion_id=sesion_id)


@role_required("PROFESSOR", "COORDINATOR", "DIRECTOR")
def descartar_registro(request, sesion_id, registro_id):
    """Marca una alerta como revisada (el profesor ya identificó a la persona)."""
    if request.method != "POST":
        return redirect("sesion_detalle", sesion_id=sesion_id)

    sesion = get_object_or_404(
        SesionClase.objects.select_related(
            "asignacion_clase__asignatura", "asignacion_clase__profesor"
        ),
        pk=sesion_id,
    )
    if not _puede_gestionar(request.user, sesion):
        return redirect("sesion_detalle", sesion_id=sesion_id)

    RegistroAsistencia.objects.filter(
        pk=registro_id, sesion_id=sesion_id
    ).update(alerta_revisada=True)
    return redirect("sesion_detalle", sesion_id=sesion_id)


class AuditoriaSeguridadView(RoleRequiredMixin, ListView):
    allowed_roles = ['COORDINATOR', 'DIRECTOR'] 
    template_name = 'coordinacion/auditoria_seguridad.html'
    context_object_name = 'alertas_seguridad'

    def get_queryset(self):
        # Filtramos solo los registros marcados como fraude
        return RegistroAsistencia.objects.filter(
            es_fraude=True
        ).select_related(
            'sesion__asignacion_clase__asignatura', 
            'estudiante__user'
        ).order_by('-sesion__fecha', '-hora_entrada')


class ReportesAsistenciaView(RoleRequiredMixin, ListView):
    model = RegistroAsistencia
    allowed_roles = ['COORDINATOR', 'DIRECTOR']
    template_name = 'coordinacion/reportes_asistencia.html'
    context_object_name = 'reportes'

    def get_queryset(self):
        queryset = RegistroAsistencia.objects.select_related(
            'sesion__asignacion_clase__asignatura', 
            'estudiante__user'
        ).all().order_by('-sesion__fecha', '-hora_entrada')
        
        q = self.request.GET.get('q')
        fecha = self.request.GET.get('fecha')
        
        if q:
            queryset = queryset.filter(
                Q(estudiante__user__first_name__icontains=q) |
                Q(estudiante__user__last_name__icontains=q) |
                Q(estudiante__matricula__icontains=q) |
                Q(sesion__asignacion_clase__asignatura__nombre__icontains=q)
            )
        if fecha:
            queryset = queryset.filter(sesion__fecha=fecha)
            
        return queryset


class ClaseEnVivoView(RoleRequiredMixin, DetailView):
    model = SesionClase
    template_name = "academic/monitor_clase.html"
    context_object_name = "sesion"
    allowed_roles = [User.Role.PROFESSOR]
    pk_url_kwarg = "session_id"

    def get_object(self, queryset=None):
        sesion = super().get_object(queryset)
        if not self.request.user.is_superuser and sesion.asignacion_clase.profesor != self.request.user:
            raise PermissionDenied("no tienes permiso para visualizar esta sesión de clase.")
        return sesion

    def get_context_data(self, **kwargs):
        context = super().get_context_data(**kwargs)
        sesion = self.object
        
        # obtener asistencias
        asistencias = RegistroAsistencia.objects.filter(sesion=sesion).select_related("estudiante__user")
        asistencias_map = {ast.estudiante_id: ast for ast in asistencias}
        
        # obtener estudiantes inscritos
        inscripciones = Inscripcion.objects.filter(
            asignacion_clase=sesion.asignacion_clase
        ).select_related("estudiante__user")
        
        # pre-procesar estudiantes con su asistencia correspondiente para el template
        estudiantes_monitoreo = []
        for insc in inscripciones:
            estudiantes_monitoreo.append({
                "estudiante": insc.estudiante,
                "asistencia": asistencias_map.get(insc.estudiante_id)
            })
        context["estudiantes_monitoreo"] = estudiantes_monitoreo

        # estudiantes_ausentes: filtra los estudiantes inscritos en la sección que NO tienen un RegistroAsistencia para la sesión actual
        asistencia_student_ids = asistencias.values_list("estudiante_id", flat=True)
        context["estudiantes_ausentes"] = [
            insc.estudiante for insc in inscripciones if insc.estudiante_id not in asistencia_student_ids
        ]
        
        # Partition assistance records to separate registered students from unregistered/unknown faces
        context["registros_asistencia"] = asistencias
        context["presentes_seccion"] = [ast for ast in asistencias if ast.estudiante is not None]
        context["desconocidos_detectados"] = [ast for ast in asistencias if ast.estudiante is None]
        
        return context

    def post(self, request, session_id):
        sesion = get_object_or_404(SesionClase, pk=session_id)
        # Check permissions: only the assigned professor (or a superuser) can finalize the session
        if not request.user.is_superuser and sesion.asignacion_clase.profesor != request.user:
            raise PermissionDenied("no tienes permiso para modificar esta sesión de clase.")
        
        notas = request.POST.get('notas_profesor', '')
        sesion.notas_profesor = notas
        sesion.estado = SesionClase.Estado.FINALIZADA
        sesion.save()

        # Iterate over attendance records and copy last seen time to exit time
        for ast in RegistroAsistencia.objects.filter(sesion=sesion):
            if ast.ultima_vez_visto:
                ast.hora_salida = ast.ultima_vez_visto
                ast.save()
        
        return redirect('academic:panel-profesor')


class ResolverAlertaAPI(RoleRequiredMixin, View):
    allowed_roles = [User.Role.PROFESSOR]

    def post(self, request, *args, **kwargs):
        try:
            data = json.loads(request.body)
            registro_id = data.get("registro_id")
            accion = data.get("accion")
        except json.JSONDecodeError:
            return JsonResponse({"status": "error", "message": "JSON inválido."}, status=400)

        if not registro_id or not accion:
            return JsonResponse({"status": "error", "message": "Parámetros incompletos."}, status=400)

        registro = get_object_or_404(RegistroAsistencia, pk=registro_id)

        # Check permissions: only the assigned professor of the session (or superuser) can resolve
        if not request.user.is_superuser and registro.sesion.asignacion_clase.profesor != request.user:
            return JsonResponse({"status": "error", "message": "no tienes permiso para modificar este registro."}, status=403)

        if accion == "falsa_alarma":
            registro.es_fraude = False
            registro.alerta_revisada = True
            registro.notas_auditoria = "Marcado como falsa alarma por el profesor"
            registro.save()
        elif accion == "confirmar_fraude":
            registro.es_fraude = True
            registro.alerta_revisada = True
            registro.notas_auditoria = "Fraude confirmado por el profesor"
            registro.save()
        else:
            return JsonResponse({"status": "error", "message": "Acción no válida."}, status=400)

        return JsonResponse({"status": "success"})


import threading
from core.procesador_batch import procesar_batch_imagenes

class ProcesarDatasetView(RoleRequiredMixin, View):
    allowed_roles = [User.Role.PROFESSOR, User.Role.COORDINATOR, User.Role.DIRECTOR]

    def post(self, request, session_id, *args, **kwargs):
        sesion = get_object_or_404(SesionClase, pk=session_id)
        
        # Check permissions: only the assigned professor, coordinators, or directors can run this
        if not request.user.is_superuser and request.user.role not in ['COORDINATOR', 'DIRECTOR'] and sesion.asignacion_clase.profesor != request.user:
            return JsonResponse({"status": "error", "message": "No tienes permiso para ejecutar el procesamiento en esta sesión de clase."}, status=403)

        try:
            data = json.loads(request.body) if request.body else {}
        except json.JSONDecodeError:
            data = {}

        ruta_carpeta = data.get('ruta_carpeta', 'data/images/')

        # Synchronously clear previous database records and notes for a clean 0-state
        RegistroAsistencia.objects.filter(sesion=sesion).delete()
        sesion.notas_profesor = ""
        sesion.save()

        # Synchronously delete the media/batch_processed/<session_id> folder
        import os
        import shutil
        from django.conf import settings
        status_dir = os.path.join(settings.MEDIA_ROOT, 'batch_processed', str(session_id))
        if os.path.exists(status_dir):
            try:
                shutil.rmtree(status_dir)
            except Exception:
                pass

        # Start the batch processing task in a background thread
        thread = threading.Thread(
            target=procesar_batch_imagenes,
            args=(session_id, ruta_carpeta)
        )
        thread.start()

        return JsonResponse({
            "status": "success",
            "message": "Procesamiento batch de imágenes iniciado en segundo plano."
        })


class LimpiarSesionView(RoleRequiredMixin, View):
    allowed_roles = [User.Role.PROFESSOR, User.Role.COORDINATOR, User.Role.DIRECTOR]

    def post(self, request, session_id, *args, **kwargs):
        sesion = get_object_or_404(SesionClase, pk=session_id)
        
        # Check permissions
        if not request.user.is_superuser and request.user.role not in ['COORDINATOR', 'DIRECTOR'] and sesion.asignacion_clase.profesor != request.user:
            return JsonResponse({"status": "error", "message": "No tienes permiso para vaciar la asistencia en esta sesión de clase."}, status=403)

        # Clear database records
        RegistroAsistencia.objects.filter(sesion=sesion).delete()
        sesion.notas_profesor = ""
        sesion.save()

        # Delete batch_processed status files on disk
        import os
        import shutil
        from django.conf import settings
        status_dir = os.path.join(settings.MEDIA_ROOT, 'batch_processed', str(session_id))
        if os.path.exists(status_dir):
            try:
                shutil.rmtree(status_dir)
            except Exception:
                pass

        return JsonResponse({
            "status": "success",
            "message": "Registros de asistencia y archivos de procesamiento limpiados exitosamente."
        })