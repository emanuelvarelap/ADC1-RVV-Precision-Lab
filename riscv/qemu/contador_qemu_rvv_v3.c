
/*
 * Contador QEMU RVV v3.
 *
 * Instrumenta instrucciones dinamicas RISC-V:
 * - Totales
 * - Configuracion vectorial
 * - Cargas y escrituras vectoriales
 * - Extension de signo
 * - Multiplicacion-acumulacion entera y flotante
 *
 * Incluye arranque, bibliotecas y validacion.
 * NO mide ciclos, velocidad ni trafico DRAM.
 *
 * Compilar en el ANFITRION con GCC nativo.
 */

#include <qemu-plugin.h>
#include <glib.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

QEMU_PLUGIN_EXPORT int qemu_plugin_version =
    QEMU_PLUGIN_VERSION;

enum {
    TOTAL,
    VSET,
    VLE8,
    VLE16,
    VLE32,
    VSE8,
    VSE16,
    VSE32,
    VSEXT,
    VWMACC,
    VFMACC,
    NUM_COUNTERS
};

static uint64_t counts[NUM_COUNTERS];
static uint64_t mem_reads = 0;
static uint64_t mem_writes = 0;
static int reportado = 0;


static void instruction_executed(
    unsigned int vcpu,
    void *userdata
) {
    (void)vcpu;

    uintptr_t kind = (uintptr_t)userdata;

    __atomic_fetch_add(
        &counts[TOTAL],
        1,
        __ATOMIC_RELAXED
    );

    if (kind != TOTAL && kind < NUM_COUNTERS) {
        __atomic_fetch_add(
            &counts[kind],
            1,
            __ATOMIC_RELAXED
        );
    }
}


static void memory_accessed(
    unsigned int vcpu,
    qemu_plugin_meminfo_t info,
    uint64_t vaddr,
    void *userdata
) {
    (void)vcpu;
    (void)vaddr;
    (void)userdata;

    uint64_t *counter =
        qemu_plugin_mem_is_store(info)
            ? &mem_writes
            : &mem_reads;

    __atomic_fetch_add(
        counter,
        1,
        __ATOMIC_RELAXED
    );
}


static uintptr_t clasificar(const char *disas) {

    if (!disas)
        return TOTAL;

    if (strstr(disas, "vsetvl") ||
        strstr(disas, "vsetivli"))
        return VSET;

    if (strstr(disas, "vle8.v"))
        return VLE8;

    if (strstr(disas, "vle16.v"))
        return VLE16;

    if (strstr(disas, "vle32.v"))
        return VLE32;

    if (strstr(disas, "vse8.v"))
        return VSE8;

    if (strstr(disas, "vse16.v"))
        return VSE16;

    if (strstr(disas, "vse32.v"))
        return VSE32;

    if (strstr(disas, "vsext."))
        return VSEXT;

    if (strstr(disas, "vwmacc."))
        return VWMACC;

    if (strstr(disas, "vfmacc."))
        return VFMACC;

    return TOTAL;
}


static void translated_block(
    struct qemu_plugin_tb *tb,
    void *userdata
) {
    (void)userdata;

    size_t n = qemu_plugin_tb_n_insns(tb);

    for (size_t i = 0; i < n; ++i) {

        struct qemu_plugin_insn *insn =
            qemu_plugin_tb_get_insn(tb, i);

        char *disas =
            qemu_plugin_insn_disas(insn);

        uintptr_t kind = clasificar(disas);

        if (disas)
            g_free(disas);

        qemu_plugin_register_vcpu_insn_exec_cb(
            insn,
            instruction_executed,
            QEMU_PLUGIN_CB_NO_REGS,
            (void *)kind
        );

        qemu_plugin_register_vcpu_mem_cb(
            insn,
            memory_accessed,
            QEMU_PLUGIN_CB_NO_REGS,
            QEMU_PLUGIN_MEM_RW,
            NULL
        );
    }
}


static void report(void *userdata) {

    (void)userdata;

    if (__atomic_exchange_n(
        &reportado,
        1,
        __ATOMIC_RELAXED
    )) {
        return;
    }

    char msg[2048];

    snprintf(
        msg,
        sizeof(msg),

        "\n=== CONTEO DINAMICO QEMU V3 ===\n"
        "Instrucciones invitadas totales: %llu\n"
        "\n"
        "CONFIGURACION VECTORIAL\n"
        "RVV vsetvl*:     %llu\n"
        "\n"
        "CARGAS VECTORIALES\n"
        "RVV vle8.v:      %llu\n"
        "RVV vle16.v:     %llu\n"
        "RVV vle32.v:     %llu\n"
        "\n"
        "ESCRITURAS VECTORIALES\n"
        "RVV vse8.v:      %llu\n"
        "RVV vse16.v:     %llu\n"
        "RVV vse32.v:     %llu\n"
        "\n"
        "ARITMETICA VECTORIAL\n"
        "RVV vsext.*:     %llu\n"
        "RVV vwmacc.*:    %llu\n"
        "RVV vfmacc.*:    %llu\n"
        "\n"
        "EVENTOS DE MEMORIA\n"
        "Lecturas:        %llu\n"
        "Escrituras:      %llu\n"
        "\n"
        "Incluye arranque, bibliotecas y validacion.\n"
        "No equivale a ciclos ni trafico DRAM.\n"
        "================================\n",

        (unsigned long long)counts[TOTAL],
        (unsigned long long)counts[VSET],

        (unsigned long long)counts[VLE8],
        (unsigned long long)counts[VLE16],
        (unsigned long long)counts[VLE32],

        (unsigned long long)counts[VSE8],
        (unsigned long long)counts[VSE16],
        (unsigned long long)counts[VSE32],

        (unsigned long long)counts[VSEXT],
        (unsigned long long)counts[VWMACC],
        (unsigned long long)counts[VFMACC],

        (unsigned long long)mem_reads,
        (unsigned long long)mem_writes
    );

    fputs(msg, stderr);
    fflush(stderr);
}


/*
 * Linux RISC-V:
 * syscall 93 = exit
 * syscall 94 = exit_group
 *
 * Reportar antes de terminar.
 */

static void syscall_enter(
    unsigned int vcpu,
    int64_t num,
    uint64_t a1,
    uint64_t a2,
    uint64_t a3,
    uint64_t a4,
    uint64_t a5,
    uint64_t a6,
    uint64_t a7,
    uint64_t a8,
    void *userdata
) {
    (void)vcpu;
    (void)a1;
    (void)a2;
    (void)a3;
    (void)a4;
    (void)a5;
    (void)a6;
    (void)a7;
    (void)a8;
    (void)userdata;

    if (num == 93 || num == 94)
        report(NULL);
}


QEMU_PLUGIN_EXPORT int qemu_plugin_install(
    qemu_plugin_id_t id,
    const qemu_info_t *info,
    int argc,
    char **argv
) {
    (void)info;
    (void)argc;
    (void)argv;

    qemu_plugin_register_vcpu_tb_trans_cb(
        id,
        translated_block,
        NULL
    );

    qemu_plugin_register_atexit_cb(
        id,
        report,
        NULL
    );

    qemu_plugin_register_vcpu_syscall_cb(
        id,
        syscall_enter,
        NULL
    );

    fprintf(
        stderr,
        "[contador v3] Plugin QEMU cargado.\n"
    );

    return 0;
}
