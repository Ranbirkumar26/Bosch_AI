#!/bin/sh
# prints: dataset <TAB> file <TAB> original line number <TAB> line      (Vector cannot number lines itself)
emit() {
  awk -v d="$1" -v f="$(basename "$2")" -v max="$3" 'max > 0 && NR > max { exit } { sub(/\r$/, ""); print d "\t" f "\t" NR "\t" $0 }' "$2"
}
emit HDFS      /loghub/HDFS/HDFS_2k.log                0
emit OpenStack /data/openstack/openstack_normal1.log   0
emit OpenStack /data/openstack/openstack_abnormal.log  0
emit OpenStack /data/openstack/openstack_normal2.log   0
emit BGL       /data/bgl/BGL.log                       400000
exec tail -f /dev/null    # stay up like a real collector
