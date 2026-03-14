
Function(
    name=Literal(val='prgm1'), 
    args=(Alias(name='G'), Alias(name='n')), 
    body=Body(
        bodies=(
            EinsumBasicBlock(
                bodies=(
                    Einsum(
                        op=Literal(val=<function promote_min at 0x106f6c0e0>), 
                        is_inplace=False, 
                        tns=Alias(name='G'), 
                        idxs=(Index(name='i'), Index(name='j')), 
                        arg=Call(op=Literal(val=<built-in function add>), args=(Access(tns=Alias(name='G'), idxs=(Index(name='i'), Index(name='k'))), Access(tns=Alias(name='G'), idxs=(Index(name='k'), Index(name='j')))))
                    ), 
                    Einsum(
                        op=Literal(val=<function overwrite at 0x106f6c040>), 
                        is_inplace=False, 
                        tns=Alias(name='n'), 
                        idxs=(), 
                        arg=Call(op=Literal(val=<built-in function sub>), args=(Access(tns=Alias(name='n'), idxs=()), Literal(val=1)))
                    )
                )
            ), 
            Loop(cond=Call(op=Literal(val=<built-in function gt>), args=(Access(tns=Alias(name='n'), idxs=()), Literal(val=0))), bodies=(EinsumBasicBlock(bodies=(Einsum(op=Literal(val=<function promote_min at 0x106f6c0e0>), is_inplace=True, tns=Alias(name='G'), idxs=(Index(name='i'), Index(name='j')), arg=Call(op=Literal(val=<built-in function add>), args=(Access(tns=Alias(name='G'), idxs=(Index(name='i'), Index(name='k'))), Access(tns=Alias(name='G'), idxs=(Index(name='k'), Index(name='j')))))), Einsum(op=Literal(val=<function overwrite at 0x106f6c040>), is_inplace=False, tns=Alias(name='n'), idxs=(), arg=Call(op=Literal(val=<built-in function sub>), args=(Access(tns=Alias(name='n'), idxs=()), Literal(val=1)))))),)), 
            EinsumBasicBlock(bodies=(Einsum(op=Literal(val=<function overwrite at 0x106f6c040>), is_inplace=False, tns=Alias(name='n'), idxs=(), arg=Call(op=Literal(val=<built-in function sub>), args=(Access(tns=Alias(name='n'), idxs=()), Literal(val=1)))),)), Produces(args=(Alias(name='G'),)))))