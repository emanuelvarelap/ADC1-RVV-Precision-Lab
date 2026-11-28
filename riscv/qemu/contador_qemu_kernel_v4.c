/*
 * Contador QEMU v4: instrucciones dentro de un kernel.
 *
 * Parametros del plugin:
 *   start=0xDIRECCION
 *   size=0xTAMANO
 *
 * Solo instrumenta instrucciones con PC en:
 * [start, start + size)
 *
 * No mide ciclos ni tiempo real.
 */

#include <qemu-plugin.h>
#include <glib.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version =
    QEMU_PLUGIN_VERSION;

enum {
    TOTAL,
    VSET,
    VLE8,
    VLE32,
    VSE32,
    VSEXT,
    VWMACC,
    VFMACC,
    NUM_COUNTERS
};

static uint64_t counts[NUM_COUNTERS];
static uint64_t mem_reads = 0;
static uint64_t mem_writes = 0;

static uint64_t pc_inicio = 0;
static uint64_t pc_fin = 0;
static int reportado = 0;


static uintptr_t clasificar(const char *d) {
    if (!d) return TOTAL;

    if (strstr(d, "vsetvl") ||
        strstr(d, "vsetivli")) return VSET;

    if (strstr(d, "vle8.v")) return VLE8;
    if (strstr(d, "vle32.v")) return VLE32;
    if (strstr(d, "vse32.v")) return VSE32;
    if (strstr(d, "vsext.")) return VSEXT;
    if (strstr(d, "vwmacc.")) return VWMACC;
    if (strstr(d, "vfmacc.")) return VFMACC;

    return TOTAL;
}


static void instruccion(
    unsigned int vcpu,
    void *userdata
) {
    (void)vcpu;

    uintptr_t tipo = (uintptr_t)userdata;

    __atomic_fetch_add(
        &counts[TOTAL], 1, __ATOMIC_RELAXED
    );

    if (tipo != TOTAL && tipo < NUM_COUNTERS) {
        __atomic_fetch_add(
            &counts[tipo], 1, __ATOMIC_RELAXED
        );
    }
}


static void acceso_memoria(
    unsigned int vcpu,
    qemu_plugin_meminfo_t info,
    uint64_t direccion,
    void *userdata
) {
    (void)vcpu;
    (void)direccion;
    (void)userdata;

    uint64_t *contador =
        qemu_plugin_mem_is_store(info)
        ? &mem_writes
        : &mem_reads;

    __atomic_fetch_add(
        contador, 1, __ATOMIC_RELAXED
    );
}


static void bloque_traducido(
    struct qemu_plugin_tb *tb,
    void *userdata
) {
    (void)userdata;

    size_t n = qemu_plugin_tb_n_insns(tb);

    for (size_t i = 0; i < n; i++) {

        struct qemu_plugin_insn *insn =
            qemu_plugin_tb_get_insn(tb, i);

        uint64_t pc = qemu_plugin_insn_vaddr(insn);

        /* Excluir todo lo que este fuera del kernel. */
        if (pc < pc_inicio || pc >= pc_fin) {
            continue;
        }

        char *disas = qemu_plugin_insn_disas(insn);
        uintptr_t tipo = clasificar(disas);

        if (disas) g_free(disas);

        qemu_plugin_register_vcpu_insn_exec_cb(
            insn,
            instruccion,
            QEMU_PLUGIN_CB_NO_REGS,
            (void *)tipo
        );

        qemu_plugin_register_vcpu_mem_cb(
            insn,
            acceso_memoria,
            QEMU_PLUGIN_CB_NO_REGS,
            QEMU_PLUGIN_MEM_RW,
            NULL
        );
    }
}


static void reporte(void *userdata) {
    (void)userdata;

    if (__atomic_exchange_n(
        &reportado, 1, __ATOMIC_RELAXED
    )) {
        return;
    }

    fprintf(stderr,
        "\n=== CONTEO KERNEL AISLADO V4 ===\n"
        "Rango PC: 0x%llx - 0x%llx (exclusivo)\n"
        "Instrucciones kernel: %llu\n"
        "vsetvl*:  %llu\n"
        "vle8.v:   %llu\n"
        "vle32.v:  %llu\n"
        "vse32.v:  %llu\n"
        "vsext.*:  %llu\n"
        "vwmacc.*: %llu\n"
        "vfmacc.*: %llu\n"
        "Eventos lectura kernel: %llu\n"
        "Eventos escritura kernel: %llu\n"
        "No incluye codigo fuera del rango PC.\n"
        "No mide ciclos ni energia.\n"
        "================================\n",

        (unsigned long long)pc_inicio,
        (unsigned long long)pc_fin,
        (unsigned long long)counts[TOTAL],
        (unsigned long long)counts[VSET],
        (unsigned long long)counts[VLE8],
        (unsigned long long)counts[VLE32],
        (unsigned long long)counts[VSE32],
        (unsigned long long)counts[VSEXT],
        (unsigned long long)counts[VWMACC],
        (unsigned long long)counts[VFMACC],
        (unsigned long long)mem_reads,
        (unsigned long long)mem_writes
    );

    fflush(stderr);
}


/* Reportar antes del exit de Linux RISC-V. */
static void syscall_enter(
    unsigned int vcpu,
    int64_t num,
    uint64_t a1, uint64_t a2,
    uint64_t a3, uint64_t a4,
    uint64_t a5, uint64_t a6,
    uint64_t a7, uint64_t a8,
    void *userdata
) {
    (void)vcpu;
    (void)a1; (void)a2;
    (void)a3; (void)a4;
    (void)a5; (void)a6;
    (void)a7; (void)a8;
    (void)userdata;

    if (num == 93 || num == 94) {
        reporte(NULL);
    }
}


static int leer_numero(
    const char *texto,
    uint64_t *resultado
) {
    char *fin;
    errno = 0;

    unsigned long long valor =
        strtoull(texto, &fin, 0);

    if (errno || fin == texto || *fin != '\0') {
        return 0;
    }

    *resultado = (uint64_t)valor;
    return 1;
}


QEMU_PLUGIN_EXPORT int qemu_plugin_install(
    qemu_plugin_id_t id,
    const qemu_info_t *info,
    int argc,
    char **argv
) {
    (void)info;

    uint64_t inicio = 0;
    uint64_t tamano = 0;

    int tiene_inicio = 0;
    int tiene_tamano = 0;

    for (int i = 0; i < argc; i++) {

        if (strncmp(argv[i], "start=", 6) == 0) {
            tiene_inicio = leer_numero(
                argv[i] + 6, &inicio
            );

            if (!tiene_inicio) return -1;

        } else if (strncmp(argv[i], "size=", 5) == 0) {
            tiene_tamano = leer_numero(
                argv[i] + 5, &tamano
            );

            if (!tiene_tamano) return -1;

        } else {
            fprintf(stderr,
                "Parametro desconocido: %s\n", argv[i]
            );
            return -1;
        }
    }

    if (!tiene_inicio || !tiene_tamano ||
        tamano == 0 ||
        inicio > UINT64_MAX - tamano) {

        fprintf(stderr,
            "Uso: -plugin archivo.so,"
            "start=0xDIRECCION,size=0xTAMANO\n"
        );
        return -1;
    }

    pc_inicio = inicio;
    pc_fin = inicio + tamano;

    qemu_plugin_register_vcpu_tb_trans_cb(
        id, bloque_traducido, NULL
    );

    qemu_plugin_register_atexit_cb(
        id, reporte, NULL
    );

    qemu_plugin_register_vcpu_syscall_cb(
        id, syscall_enter, NULL
    );

    fprintf(stderr,
        "[kernel v4] Instrumentando "
        "0x%llx - 0x%llx\n",
        (unsigned long long)pc_inicio,
        (unsigned long long)pc_fin
    );

    return 0;
}
