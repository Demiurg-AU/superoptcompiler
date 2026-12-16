typedef void (*cb_t)(void);
void outer_call(cb_t cb){ cb(); }
