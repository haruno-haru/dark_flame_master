#ifndef DFM_TEST_MOCK_ERL_NIF_H
#define DFM_TEST_MOCK_ERL_NIF_H

#include <assert.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef uint64_t ERL_NIF_TERM;
typedef uint64_t ErlNifUInt64;
typedef int64_t ErlNifSInt64;
typedef int ErlNifPid;

#define ERL_NIF_DIRTY_JOB_CPU_BOUND 1
#define ERL_NIF_DIRTY_JOB_IO_BOUND 2
#define ERL_NIF_RT_CREATE 1
#define ERL_NIF_RT_TAKEOVER 2

typedef enum {
    ERL_NIF_RT_CREATE_ENUM = 1,
    ERL_NIF_RT_TAKEOVER_ENUM = 2
} ErlNifResourceFlags;

typedef struct ErlNifEnv ErlNifEnv;
typedef void ErlNifResourceDtor(ErlNifEnv *env, void *obj);

typedef struct ErlNifResourceType {
    const char *name;
    ErlNifResourceDtor *dtor;
} ErlNifResourceType;

typedef struct {
    unsigned char *data;
    size_t size;
} ErlNifBinary;

typedef struct {
    const char *name;
    unsigned arity;
    ERL_NIF_TERM (*fptr)(ErlNifEnv *env, int argc, const ERL_NIF_TERM argv[]);
    unsigned flags;
} ErlNifFunc;

#define ERL_NIF_INIT(NAME, FUNCS, LOAD, RELOAD, UPGRADE, UNLOAD) \
    static int dfm_test_nif_init_placeholder(void) {             \
        (void)(FUNCS); (void)(LOAD); (void)(UPGRADE);            \
        return 0;                                                \
    }

/* Mock term kinds stored in an env-owned arena for leak-free ASan/TSan runs. */
enum {
    MOCK_TERM_ATOM = 1,
    MOCK_TERM_INT = 2,
    MOCK_TERM_UINT = 3,
    MOCK_TERM_BIN = 4,
    MOCK_TERM_LIST = 5,
    MOCK_TERM_TUPLE = 6,
    MOCK_TERM_RES = 7,
    MOCK_TERM_REF = 8,
    MOCK_TERM_MAP = 9,
    MOCK_TERM_BADARG = 10
};

typedef struct MockTermNode {
    int kind;
    struct MockTermNode *next;
    int64_t ival;
    uint64_t uval;
    unsigned char *bin_data;
    size_t bin_size;
    ERL_NIF_TERM head;
    ERL_NIF_TERM tail;
    ERL_NIF_TERM *elems;
    unsigned int arity;
    void *res_obj;
    ErlNifResourceType *res_type;
    char atom_name[64];
} MockTermNode;

typedef struct MockResHdr {
    ErlNifResourceType *type;
    _Atomic int32_t refcount;
    size_t size;
    _Alignas(16) unsigned char payload[];
} MockResHdr;

struct ErlNifEnv {
    pthread_mutex_t lock;
    MockTermNode *nodes;
    int is_static;
};

/* Global atom table (process-lifetime, tiny fixed table, zero leaks). */
static pthread_mutex_t g_mock_atom_lock = PTHREAD_MUTEX_INITIALIZER;
static MockTermNode g_mock_atoms[256];
static int g_mock_atom_count = 0;

static MockTermNode g_mock_badarg_node = { .kind = MOCK_TERM_BADARG };
static MockTermNode g_mock_nil_node = { .kind = MOCK_TERM_LIST, .arity = 0 };
static MockTermNode g_mock_ref_node = { .kind = MOCK_TERM_REF };

/* Resource allocation fault injection for OOM tests. */
static _Thread_local ErlNifResourceType *g_mock_fail_res_type = NULL;
static _Thread_local int g_mock_fail_res_next = 0;

static _Atomic int g_mock_process_alive = 1;
static _Atomic uint64_t g_mock_send_count = 0;
static _Atomic uint64_t g_mock_env_free_count = 0;
static void (*g_mock_env_free_hook)(ErlNifEnv *env) = NULL;
static void (*g_mock_send_hook)(ErlNifEnv *msg_env, ERL_NIF_TERM msg) = NULL;

static inline MockTermNode *mock_node(ERL_NIF_TERM t) {
    return (MockTermNode *)(uintptr_t)t;
}

static inline ERL_NIF_TERM mock_term(MockTermNode *n) {
    return (ERL_NIF_TERM)(uintptr_t)n;
}

static inline MockTermNode *mock_env_alloc_node(ErlNifEnv *env, int kind) {
    MockTermNode *n = (MockTermNode *)calloc(1, sizeof(MockTermNode));
    if (!n) return NULL;
    n->kind = kind;
    if (env) {
        pthread_mutex_lock(&env->lock);
        n->next = env->nodes;
        env->nodes = n;
        pthread_mutex_unlock(&env->lock);
    }
    return n;
}

static inline ErlNifEnv *enif_alloc_env(void) {
    ErlNifEnv *e = (ErlNifEnv *)calloc(1, sizeof(ErlNifEnv));
    if (!e) return NULL;
    pthread_mutex_init(&e->lock, NULL);
    return e;
}

static inline void enif_free_env(ErlNifEnv *env) {
    if (!env) return;
    if (g_mock_env_free_hook != NULL) {
        g_mock_env_free_hook(env);
    }
    MockTermNode *cur = env->nodes;
    env->nodes = NULL;
    while (cur) {
        MockTermNode *nx = cur->next;
        free(cur->bin_data);
        free(cur->elems);
        if (cur->kind == MOCK_TERM_RES && cur->res_obj != NULL) {
            MockResHdr *h = (MockResHdr *)((unsigned char *)cur->res_obj - offsetof(MockResHdr, payload));
            int32_t prev = atomic_fetch_sub_explicit(&h->refcount, 1, memory_order_acq_rel);
            assert(prev >= 1);
            if (prev == 1) {
                if (h->type && h->type->dtor) h->type->dtor(NULL, h->payload);
                free(h);
            }
        }
        free(cur);
        cur = nx;
    }
    if (!env->is_static) {
        pthread_mutex_destroy(&env->lock);
        free(env);
        atomic_fetch_add_explicit(&g_mock_env_free_count, 1, memory_order_release);
    }
}

static inline ErlNifResourceType *enif_open_resource_type(
    ErlNifEnv *env,
    const char *module_str,
    const char *name,
    ErlNifResourceDtor *dtor,
    ErlNifResourceFlags flags,
    ErlNifResourceFlags *tried
) {
    (void)env; (void)module_str; (void)flags;
    static ErlNifResourceType g_rtypes[64];
    static int g_rtype_count = 0;
    for (int i = 0; i < g_rtype_count; i++) {
        if (strcmp(g_rtypes[i].name, name) == 0) {
            if (g_rtypes[i].dtor != dtor) g_rtypes[i].dtor = dtor;
            if (tried) *tried = (ErlNifResourceFlags)ERL_NIF_RT_TAKEOVER;
            return &g_rtypes[i];
        }
    }
    if (tried) *tried = (ErlNifResourceFlags)ERL_NIF_RT_CREATE;
    if (g_rtype_count >= 64) return NULL;
    ErlNifResourceType *rt = &g_rtypes[g_rtype_count++];
    rt->name = name;
    rt->dtor = dtor;
    return rt;
}

static inline void *enif_alloc_resource(ErlNifResourceType *type, size_t size) {
    if (g_mock_fail_res_next && (g_mock_fail_res_type == NULL || g_mock_fail_res_type == type)) {
        g_mock_fail_res_next = 0;
        return NULL;
    }
    /* Match real ERTS: resource payloads are uninitialized (poison with 0xA5 to catch missing init). */
    MockResHdr *h = (MockResHdr *)malloc(sizeof(MockResHdr) + size);
    if (!h) return NULL;
    h->type = type;
    h->size = size;
    atomic_init(&h->refcount, 1);
    if (size > 0) {
        memset(h->payload, 0xA5, size);
    }
    return h->payload;
}

static inline void enif_keep_resource(void *obj) {
    assert(obj != NULL);
    MockResHdr *h = (MockResHdr *)((unsigned char *)obj - offsetof(MockResHdr, payload));
    atomic_fetch_add_explicit(&h->refcount, 1, memory_order_relaxed);
}

static inline void enif_release_resource(void *obj) {
    assert(obj != NULL);
    MockResHdr *h = (MockResHdr *)((unsigned char *)obj - offsetof(MockResHdr, payload));
    int32_t prev = atomic_fetch_sub_explicit(&h->refcount, 1, memory_order_acq_rel);
    assert(prev >= 1);
    if (prev == 1) {
        if (h->type && h->type->dtor) h->type->dtor(NULL, h->payload);
        free(h);
    }
}

static inline ERL_NIF_TERM enif_make_resource(ErlNifEnv *env, void *obj) {
    assert(obj != NULL);
    MockResHdr *h = (MockResHdr *)((unsigned char *)obj - offsetof(MockResHdr, payload));
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_RES);
    if (!n) return 0;
    enif_keep_resource(obj);
    n->res_obj = obj;
    n->res_type = h->type;
    return mock_term(n);
}

static inline ERL_NIF_TERM enif_make_resource_binary(ErlNifEnv *env, void *obj, const void *data, size_t size) {
    (void)data; (void)size;
    return enif_make_resource(env, obj);
}

static inline int enif_get_resource(ErlNifEnv *env, ERL_NIF_TERM term, ErlNifResourceType *type, void **objp) {
    (void)env;
    MockTermNode *n = mock_node(term);
    if (!n || n->kind != MOCK_TERM_RES || n->res_type != type) return 0;
    *objp = n->res_obj;
    return 1;
}

static inline ERL_NIF_TERM enif_make_atom(ErlNifEnv *env, const char *name) {
    (void)env;
    pthread_mutex_lock(&g_mock_atom_lock);
    for (int i = 0; i < g_mock_atom_count; i++) {
        if (strcmp(g_mock_atoms[i].atom_name, name) == 0) {
            ERL_NIF_TERM t = mock_term(&g_mock_atoms[i]);
            pthread_mutex_unlock(&g_mock_atom_lock);
            return t;
        }
    }
    MockTermNode *a = &g_mock_atoms[g_mock_atom_count++];
    a->kind = MOCK_TERM_ATOM;
    snprintf(a->atom_name, sizeof(a->atom_name), "%s", name);
    ERL_NIF_TERM t = mock_term(a);
    pthread_mutex_unlock(&g_mock_atom_lock);
    return t;
}

static inline int enif_is_identical(ERL_NIF_TERM lhs, ERL_NIF_TERM rhs) {
    return lhs == rhs;
}

static inline ERL_NIF_TERM enif_make_badarg(ErlNifEnv *env) {
    (void)env;
    return mock_term(&g_mock_badarg_node);
}

static inline ERL_NIF_TERM enif_make_ref(ErlNifEnv *env) {
    (void)env;
    return mock_term(&g_mock_ref_node);
}

static inline int enif_is_ref(ErlNifEnv *env, ERL_NIF_TERM term) {
    (void)env;
    MockTermNode *n = mock_node(term);
    return n != NULL && n->kind == MOCK_TERM_REF;
}

static inline ERL_NIF_TERM enif_make_int(ErlNifEnv *env, int i) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_INT);
    if (!n) return 0;
    n->ival = i;
    return mock_term(n);
}

static inline ERL_NIF_TERM enif_make_int64(ErlNifEnv *env, ErlNifSInt64 i) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_INT);
    if (!n) return 0;
    n->ival = i;
    return mock_term(n);
}

static inline ERL_NIF_TERM enif_make_uint(ErlNifEnv *env, unsigned int u) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_UINT);
    if (!n) return 0;
    n->uval = u;
    return mock_term(n);
}

static inline ERL_NIF_TERM enif_make_uint64(ErlNifEnv *env, ErlNifUInt64 u) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_UINT);
    if (!n) return 0;
    n->uval = u;
    return mock_term(n);
}

static inline int enif_get_int(ErlNifEnv *env, ERL_NIF_TERM term, int *ip) {
    (void)env;
    MockTermNode *n = mock_node(term);
    if (!n || n->kind != MOCK_TERM_INT) return 0;
    *ip = (int)n->ival;
    return 1;
}

static inline int enif_get_int64(ErlNifEnv *env, ERL_NIF_TERM term, ErlNifSInt64 *ip) {
    (void)env;
    MockTermNode *n = mock_node(term);
    if (!n || n->kind != MOCK_TERM_INT) return 0;
    *ip = n->ival;
    return 1;
}

static inline int enif_get_uint(ErlNifEnv *env, ERL_NIF_TERM term, unsigned int *up) {
    (void)env;
    MockTermNode *n = mock_node(term);
    if (!n || (n->kind != MOCK_TERM_UINT && n->kind != MOCK_TERM_INT)) return 0;
    *up = (n->kind == MOCK_TERM_UINT) ? (unsigned int)n->uval : (unsigned int)n->ival;
    return 1;
}

static inline int enif_get_uint64(ErlNifEnv *env, ERL_NIF_TERM term, ErlNifUInt64 *up) {
    (void)env;
    MockTermNode *n = mock_node(term);
    if (!n || (n->kind != MOCK_TERM_UINT && n->kind != MOCK_TERM_INT)) return 0;
    *up = (n->kind == MOCK_TERM_UINT) ? n->uval : (uint64_t)n->ival;
    return 1;
}

static inline unsigned char *enif_make_new_binary(ErlNifEnv *env, size_t size, ERL_NIF_TERM *termp) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_BIN);
    if (!n) return NULL;
    n->bin_data = (unsigned char *)calloc(1, size > 0 ? size : 1);
    if (!n->bin_data) return NULL;
    n->bin_size = size;
    *termp = mock_term(n);
    return n->bin_data;
}

static inline int enif_inspect_binary(ErlNifEnv *env, ERL_NIF_TERM term, ErlNifBinary *bin) {
    (void)env;
    MockTermNode *n = mock_node(term);
    if (!n || n->kind != MOCK_TERM_BIN) return 0;
    bin->data = n->bin_data;
    bin->size = n->bin_size;
    return 1;
}

static inline ERL_NIF_TERM enif_make_list(ErlNifEnv *env, unsigned cnt, ...) {
    (void)env; (void)cnt;
    return mock_term(&g_mock_nil_node);
}

static inline ERL_NIF_TERM enif_make_list_cell(ErlNifEnv *env, ERL_NIF_TERM car, ERL_NIF_TERM cdr) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_LIST);
    if (!n) return 0;
    n->head = car;
    n->tail = cdr;
    n->arity = 1;
    return mock_term(n);
}

static inline ERL_NIF_TERM enif_make_list_from_array(ErlNifEnv *env, const ERL_NIF_TERM arr[], unsigned cnt) {
    ERL_NIF_TERM acc = mock_term(&g_mock_nil_node);
    for (unsigned i = cnt; i > 0; i--) {
        acc = enif_make_list_cell(env, arr[i - 1], acc);
    }
    return acc;
}

static inline int enif_get_list_length(ErlNifEnv *env, ERL_NIF_TERM list, unsigned *len) {
    (void)env;
    unsigned c = 0;
    MockTermNode *cur = mock_node(list);
    while (cur && cur->kind == MOCK_TERM_LIST && cur->arity == 1) {
        c++;
        cur = mock_node(cur->tail);
    }
    if (!cur || cur->kind != MOCK_TERM_LIST) return 0;
    *len = c;
    return 1;
}

static inline int enif_get_list_cell(ErlNifEnv *env, ERL_NIF_TERM list, ERL_NIF_TERM *head, ERL_NIF_TERM *tail) {
    (void)env;
    MockTermNode *cur = mock_node(list);
    if (!cur || cur->kind != MOCK_TERM_LIST || cur->arity != 1) return 0;
    *head = cur->head;
    *tail = cur->tail;
    return 1;
}

static inline ERL_NIF_TERM enif_make_tuple_from_array(ErlNifEnv *env, const ERL_NIF_TERM arr[], unsigned cnt) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_TUPLE);
    if (!n) return 0;
    n->arity = cnt;
    if (cnt > 0) {
        n->elems = (ERL_NIF_TERM *)calloc(cnt, sizeof(ERL_NIF_TERM));
        if (n->elems) memcpy(n->elems, arr, cnt * sizeof(ERL_NIF_TERM));
    }
    return mock_term(n);
}

static inline ERL_NIF_TERM enif_make_tuple(ErlNifEnv *env, unsigned cnt, ...) {
    (void)cnt;
    return enif_make_tuple_from_array(env, NULL, 0);
}

static inline ERL_NIF_TERM enif_make_tuple2(ErlNifEnv *env, ERL_NIF_TERM e1, ERL_NIF_TERM e2) {
    ERL_NIF_TERM arr[2] = { e1, e2 };
    return enif_make_tuple_from_array(env, arr, 2);
}

static inline ERL_NIF_TERM enif_make_tuple3(ErlNifEnv *env, ERL_NIF_TERM e1, ERL_NIF_TERM e2, ERL_NIF_TERM e3) {
    ERL_NIF_TERM arr[3] = { e1, e2, e3 };
    return enif_make_tuple_from_array(env, arr, 3);
}

static inline ERL_NIF_TERM enif_make_tuple5(
    ErlNifEnv *env, ERL_NIF_TERM e1, ERL_NIF_TERM e2, ERL_NIF_TERM e3, ERL_NIF_TERM e4, ERL_NIF_TERM e5
) {
    ERL_NIF_TERM arr[5] = { e1, e2, e3, e4, e5 };
    return enif_make_tuple_from_array(env, arr, 5);
}

static inline int enif_get_tuple(ErlNifEnv *env, ERL_NIF_TERM tpl, int *arity, const ERL_NIF_TERM **array) {
    (void)env;
    MockTermNode *n = mock_node(tpl);
    if (!n || n->kind != MOCK_TERM_TUPLE) return 0;
    *arity = (int)n->arity;
    *array = n->elems;
    return 1;
}

static inline int enif_make_map_from_arrays(
    ErlNifEnv *env, const ERL_NIF_TERM keys[], const ERL_NIF_TERM values[], size_t cnt, ERL_NIF_TERM *map_out
) {
    MockTermNode *n = mock_env_alloc_node(env, MOCK_TERM_MAP);
    if (!n) return 0;
    if (cnt > 0) {
        n->elems = (ERL_NIF_TERM *)malloc(cnt * 2u * sizeof(ERL_NIF_TERM));
        if (!n->elems) return 0;
        for (size_t i = 0; i < cnt; i++) {
            n->elems[2u * i] = keys[i];
            n->elems[2u * i + 1u] = values[i];
        }
    }
    n->arity = (unsigned int)cnt;
    *map_out = mock_term(n);
    return 1;
}

static inline int enif_get_map_value(
    ErlNifEnv *env, ERL_NIF_TERM map, ERL_NIF_TERM key, ERL_NIF_TERM *value
) {
    (void)env;
    MockTermNode *n = mock_node(map);
    if (!n || n->kind != MOCK_TERM_MAP) return 0;
    for (unsigned int i = 0; i < n->arity; i++) {
        if (n->elems[2u * i] == key) {
            *value = n->elems[2u * i + 1u];
            return 1;
        }
    }
    return 0;
}

static inline ERL_NIF_TERM enif_make_copy(ErlNifEnv *dst_env, ERL_NIF_TERM src_term) {
    MockTermNode *s = mock_node(src_term);
    if (!s) return 0;
    if (s->kind == MOCK_TERM_ATOM || s->kind == MOCK_TERM_REF || s->kind == MOCK_TERM_BADARG) {
        return src_term;
    }
    if (s->kind == MOCK_TERM_BIN) {
        ERL_NIF_TERM out = 0;
        unsigned char *dst = enif_make_new_binary(dst_env, s->bin_size, &out);
        if (dst && s->bin_size > 0) memcpy(dst, s->bin_data, s->bin_size);
        return out;
    }
    if (s->kind == MOCK_TERM_INT) return enif_make_int64(dst_env, s->ival);
    if (s->kind == MOCK_TERM_UINT) return enif_make_uint64(dst_env, s->uval);
    if (s->kind == MOCK_TERM_RES) return enif_make_resource(dst_env, s->res_obj);
    return src_term;
}

static inline ErlNifPid *enif_self(ErlNifEnv *env, ErlNifPid *pid) {
    (void)env;
    *pid = 1;
    return pid;
}

static inline int enif_is_process_alive(ErlNifEnv *env, ErlNifPid *pid) {
    (void)env; (void)pid;
    return atomic_load_explicit(&g_mock_process_alive, memory_order_acquire);
}

static inline int enif_send(ErlNifEnv *env, const ErlNifPid *to_pid, ErlNifEnv *msg_env, ERL_NIF_TERM msg) {
    (void)env; (void)to_pid;
    if (g_mock_send_hook != NULL) {
        g_mock_send_hook(msg_env, msg);
    }
    atomic_fetch_add_explicit(&g_mock_send_count, 1, memory_order_release);
    return 1;
}

static inline int enif_getenv(const char *key, char *value, size_t *value_size) {
    if (!key || !value_size) return -1;
    const char *v = getenv(key);
    if (!v) return -1;
    size_t need = strlen(v) + 1u;
    if (!value || *value_size < need) {
        *value_size = need;
        return 1;
    }
    memcpy(value, v, need);
    *value_size = need;
    return 0;
}

#endif /* DFM_TEST_MOCK_ERL_NIF_H */
