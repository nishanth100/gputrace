#!/usr/bin/env python3
"""Explore Prometheus metrics to find correct pod resource queries."""

import sys
from prometheus_client import PrometheusClient

def main():
    url = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:9090"
    client = PrometheusClient(prometheus_url=url)
    
    print("\n" + "="*60)
    print("EXPLORING POD METRICS")
    print("="*60 + "\n")
    
    # Try different metric names for pod resources
    queries = [
        ("kube_pod_container_resource_requests", 
         'kube_pod_container_resource_requests{resource="nvidia_com_gpu"}'),
        
        ("kube_pod_resource_request", 
         'kube_pod_resource_request{resource="nvidia_com_gpu"}'),
        
        ("container_resource_requests", 
         'container_resource_requests{resource="nvidia_com_gpu"}'),
        
        ("kube_pod_container_resource_requests (all)", 
         'kube_pod_container_resource_requests'),
        
        ("All metrics with 'pod' and 'resource'",
         '{__name__=~".*pod.*resource.*"}'),
    ]
    
    for name, query in queries:
        print(f"\n{name}:")
        print(f"Query: {query}")
        result = client.query(query)
        
        if result:
            print(f"✓ Found {len(result)} results")
            if len(result) > 0:
                # Show first result with all labels
                print(f"\nSample result:")
                print(f"  Metric: {result[0]['metric']}")
                print(f"  Value: {result[0]['value'][1]}")
                
                # Show unique label keys
                if len(result) > 1:
                    all_labels = set()
                    for r in result[:10]:
                        all_labels.update(r['metric'].keys())
                    print(f"\nAvailable labels: {sorted(all_labels)}")
        else:
            print("✗ No results")
        print("-" * 60)

if __name__ == "__main__":
    main()
