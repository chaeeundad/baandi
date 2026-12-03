import sys
p=sys.argv[1]
s=open(p).read()
a="        let out = xc_evaluate(self.xc, nspin, &rho, &sigma)?;"
assert s.count(a)==1
s=s.replace(a,"""        if let Ok(dir) = std::env::var("SCRATCH_XC_DUMP") {
            let tag = if kind == Kind::Ae { "ae" } else { "ps" };
            let f = format!("{dir}/{tag}-{nspin}.bin");
            let bytes: Vec<u8> = rho.iter().chain(sigma.iter()).flat_map(|v| v.to_le_bytes()).collect();
            std::fs::write(&f, [&(rho.len() as u64).to_le_bytes()[..], &bytes[..]].concat()).unwrap();
        }
"""+a)
open(p,'w').write(s)
